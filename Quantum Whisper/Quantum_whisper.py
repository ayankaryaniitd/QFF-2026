import os
os.environ["QISKIT_PARALLEL"] = "FALSE"
import time
import base64
import hashlib
import numpy as np
import streamlit as st
from cryptography.fernet import Fernet
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

st.set_page_config(page_title="Quantum Whisper", layout="centered")


# --------------------------------------------------------------------------
# GLOBAL STATE (shared by every connected device)
# --------------------------------------------------------------------------
@st.cache_resource
def get_shared_state():
    return {"fernet_key": None, "messages": [], "info": None}


shared_state = get_shared_state()


@st.cache_resource
def get_simulator():
    """Build the noisy simulator once. No coupling map is used, so each
    circuit stays a 1-qubit circuit (fast) while keeping Manila's noise."""
    noise_model = NoiseModel.from_backend(FakeManilaV2())
    return AerSimulator(noise_model=noise_model)


# --------------------------------------------------------------------------
# BB84
# --------------------------------------------------------------------------
def encode_msg(alice_bit, alice_base):
    circuit = QuantumCircuit(1, 1)
    if alice_bit == "1":
        circuit.x(0)
    if alice_base == "1":
        circuit.h(0)
    return circuit


def intercept_msg(circuit):
    """Eve measures in a random basis and resends the qubit in that basis."""
    eve_base = str(np.random.randint(0, 2))
    if eve_base == "1":
        circuit.h(0)
    circuit.measure(0, 0)
    if eve_base == "1":
        circuit.h(0)  # re-prepare in the basis Eve measured in
    return circuit


def decode_msg(circuit, bob_base):
    if bob_base == "1":
        circuit.h(0)
    circuit.measure(0, 0)
    return circuit


def BB84(alice_key, eve_active=False):
    n = len(alice_key)
    alice_base = np.random.randint(0, 2, n)
    bob_base = np.random.randint(0, 2, n)
    circuits = []
    for i in range(n):
        circuit = encode_msg(alice_key[i], str(alice_base[i]))
        if eve_active:
            circuit = intercept_msg(circuit)
        circuits.append(decode_msg(circuit, str(bob_base[i])))
    return circuits, alice_base, bob_base


def remove_unmatch(alice_key, bob_key, alice_base, bob_base):
    ans1, ans2 = [], []
    for i in range(len(alice_key)):
        if str(alice_base[i]) != str(bob_base[i]):
            continue
        ans1.append(alice_key[i])
        ans2.append(bob_key[i])
    return "".join(ans1), "".join(ans2)


def qber(alice_key, bob_key):
    if len(alice_key) == 0:
        return 0.0
    err = sum(1 for a, b in zip(alice_key, bob_key) if a != b)
    return float(err / len(alice_key))


def random_check(alice_key, bob_key):
    """Publicly compare a random half of the sifted bits (without replacement)."""
    n = len(alice_key)
    rng = np.random.default_rng()
    checker = set(rng.choice(n, n // 2, replace=False).tolist())
    check_alice, check_bob, left_alice, left_bob = [], [], [], []
    for i in range(n):
        if i in checker:
            check_alice.append(alice_key[i])
            check_bob.append(bob_key[i])
        else:
            left_alice.append(alice_key[i])
            left_bob.append(bob_key[i])
    return (
        "".join(check_alice),
        "".join(left_alice),
        "".join(check_bob),
        "".join(left_bob),
    )


# --------------------------------------------------------------------------
# CASCADE ERROR CORRECTION
# --------------------------------------------------------------------------
class CascadeProtocol:
    def __init__(self, a_key, b_key, k1):
        self.a_key = [int(bit) for bit in a_key]
        self.b_key = [int(bit) for bit in b_key]
        self.n = len(a_key)
        self.k1 = k1
        self.total_leaked = 0
        self.blocks_history = []
        self.bit_to_blocks_map = {i: set() for i in range(self.n)}

    def get_parity(self, key_array, block_indices):
        return sum(key_array[i] for i in block_indices) % 2

    def register_block(self, pass_idx, block_idx, block_indices):
        for bit_idx in block_indices:
            self.bit_to_blocks_map[bit_idx].add((pass_idx, block_idx))

    def binary_search(self, block_indices):
        if len(block_indices) == 1:
            error_idx = block_indices[0]
            self.b_key[error_idx] = self.a_key[error_idx]
            return error_idx
        mid = len(block_indices) // 2
        left_half = block_indices[:mid]
        right_half = block_indices[mid:]
        self.total_leaked += 1
        if self.get_parity(self.a_key, left_half) != self.get_parity(self.b_key, left_half):
            return self.binary_search(left_half)
        return self.binary_search(right_half)

    def get_blocks_containing_bit(self, bit_idx):
        return self.bit_to_blocks_map[bit_idx]

    def run_pass_1(self):
        pass_1_blocks = []
        for b_idx, i in enumerate(range(0, self.n, self.k1)):
            block_indices = list(range(i, min(i + self.k1, self.n)))
            pass_1_blocks.append(block_indices)
            self.register_block(0, b_idx, block_indices)
            self.total_leaked += 1
            if self.get_parity(self.a_key, block_indices) != self.get_parity(self.b_key, block_indices):
                self.binary_search(block_indices)
        self.blocks_history.append(pass_1_blocks)

    def run_cascade(self, total_passes=4):
        self.run_pass_1()
        k_i = self.k1
        for pass_num in range(2, total_passes + 1):
            p_idx = pass_num - 1
            k_i = 2 * k_i
            # Local generator: does NOT reseed numpy's global RNG
            rng = np.random.default_rng(pass_num)
            shuffled_indices = rng.permutation(self.n).tolist()
            current_pass_blocks = []
            for b_idx, i in enumerate(range(0, self.n, k_i)):
                block_indices = shuffled_indices[i : min(i + k_i, self.n)]
                current_pass_blocks.append(block_indices)
                self.register_block(p_idx, b_idx, block_indices)
            self.blocks_history.append(current_pass_blocks)
            for block_indices in current_pass_blocks:
                self.total_leaked += 1
                if self.get_parity(self.a_key, block_indices) != self.get_parity(self.b_key, block_indices):
                    flipped_bit_idx = self.binary_search(block_indices)
                    self._cascade_effect(flipped_bit_idx)
        return "".join(str(bit) for bit in self.b_key), self.total_leaked

    def _cascade_effect(self, initial_flipped_bit):
        K_prime = set(self.get_blocks_containing_bit(initial_flipped_bit))
        while K_prime:
            odd_blocks = []
            for p_idx, b_idx in K_prime:
                block_indices = self.blocks_history[p_idx][b_idx]
                self.total_leaked += 1
                if self.get_parity(self.a_key, block_indices) != self.get_parity(self.b_key, block_indices):
                    odd_blocks.append((p_idx, b_idx))
            if not odd_blocks:
                break
            odd_blocks.sort(key=lambda x: len(self.blocks_history[x[0]][x[1]]))
            target_p_idx, target_b_idx = odd_blocks[0]
            smallest_block_indices = self.blocks_history[target_p_idx][target_b_idx]
            new_flipped_bit = self.binary_search(smallest_block_indices)
            affected_blocks = self.get_blocks_containing_bit(new_flipped_bit)
            K_prime = K_prime.symmetric_difference(affected_blocks)


# --------------------------------------------------------------------------
# FULL KEY NEGOTIATION
# --------------------------------------------------------------------------
QBER_THRESHOLD = 0.11  # standard BB84 abort threshold


def execution(key_length, eve_active):
    """Returns (fernet_key_or_None, status, info_dict)."""
    sim = get_simulator()
    rng = np.random.default_rng()

    n = key_length * 64  # enough raw bits to leave ~256 after sifting/checking
    alice_key = "".join(str(b) for b in rng.integers(0, 2, n))

    circuits, alice_base, bob_base = BB84(alice_key, eve_active)
    transpiled = transpile(circuits, sim, optimization_level=0)
    results = sim.run(transpiled, shots=1).result()

    bob_key = "".join(list(results.get_counts(i).keys())[0] for i in range(n))

    match_alice, match_bob = remove_unmatch(alice_key, bob_key, alice_base, bob_base)
    info = {"raw": n, "sifted": len(match_alice), "qber": 0.0, "final_qber": 0.0, "leaked": 0}

    if len(match_alice) < 16:
        return None, "too_short", info

    check_alice, left_alice, check_bob, left_bob = random_check(match_alice, match_bob)
    info["qber"] = qber(check_alice, check_bob)

    if info["qber"] > QBER_THRESHOLD:
        return None, "eve", info
    if len(left_alice) == 0:
        return None, "too_short", info

    if info["qber"] <= 0.01:
        k1 = 73
    elif info["qber"] <= 0.05:
        k1 = 14
    elif info["qber"] <= 0.10:
        k1 = 7
    else:
        k1 = 5

    cascade = CascadeProtocol(left_alice, left_bob, k1)
    reconciled_bob, leaked = cascade.run_cascade(total_passes=4)
    info["leaked"] = leaked
    info["final_qber"] = qber(left_alice, reconciled_bob)

    if reconciled_bob != left_alice:
        return None, "reconcile_failed", info

    hashed = hashlib.sha256(left_alice.encode("utf-8")).digest()
    fernet_key = base64.urlsafe_b64encode(hashed)
    return fernet_key, "ok", info


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("Security Model & Trust Limitations")
    st.markdown(
        """
**Security Model:**
This application uses the BB84 Quantum Key Distribution protocol. Eavesdropping
by a third party introduces detectable anomalies (quantum bit error rate, QBER)
due to Heisenberg's uncertainty principle and the no-cloning theorem.

**Limitations & Scope Note:**
A cloud-circuit simulation is not a physical quantum communication link. The
quantum states are simulated mathematically, which reproduces QKD behavior but
lacks physically secure hardware.
"""
    )

    st.markdown("---")
    st.header("QKD Control Panel")
    eve_active = st.checkbox("Simulate Eavesdropper (Eve)")
    key_len = st.slider("Key Size Factor (raw bits = value x 64)", 8, 32, 16)

    # Only one person needs to click this; the key is shared with all devices.
    if st.button("Negotiate Quantum Key", use_container_width=True, type="primary"):
        with st.status("Initializing BB84 Protocol...", expanded=True) as status:
            st.write("🌌 **Step 1:** Alice is preparing quantum states (X & Z bases)...")
            time.sleep(0.5) 
            
            st.write("📡 **Step 2:** Transmitting qubits over simulated quantum channel...")
            if eve_active:
                st.error("⚠️ **ALERT:** Eve is intercepting and measuring the states mid-transit!")
            time.sleep(0.5)
            
            st.write("📊 **Step 3:** Bob is measuring and sifting mismatched bases...")
            start_time = time.time()
            
            key_obj, exec_status, info_dict = execution(key_len, eve_active)
            
            if key_obj is not None:
                st.write("🔐 **Step 4:** Running Cascade error correction on natural hardware noise...")
                time.sleep(0.5)
                status.update(label=f"Secure Key Established in {time.time()-start_time:.2f}s!", state="complete", expanded=False)
            else:
                status.update(label="Critical Security Failure", state="error", expanded=True)


        shared_state["fernet_key"] = key_obj
        shared_state["info"] = info_dict
        shared_state["messages"] = [] 
        
        if key_obj is None and exec_status == "eve":
            st.error("🚨 **EAVESDROPPER DETECTED! Key negotiation aborted.**")
            st.info("""
            **What just happened?**
            Due to the **No-Cloning Theorem**, Eve cannot perfectly copy quantum states. 
            When she intercepted the transmission, her measurements forced the quantum states to collapse. 
            
            When Bob subsequently received and measured them, this interference manifested as a massive spike in the Quantum Bit Error Rate (QBER), exceeding the 11% security threshold. The laws of physics guarantee we can detect her presence!
            """)
        elif key_obj is None:
            st.error(f"❌ **Negotiation Failed:** {exec_status}. Try increasing the Key Size Factor.")
            
    if shared_state["info"]:
        i = shared_state["info"]
        st.markdown("---")
        st.caption("Last negotiation")
        st.write(f"Raw qubits: {i['raw']}")
        st.write(f"Sifted bits: {i['sifted']}")
        st.write(f"Sampled QBER: {i['qber']:.3f}")
        st.write(f"Post-Cascade QBER: {i['final_qber']:.3f}")
        st.write(f"Parity bits leaked: {i['leaked']}")


# --------------------------------------------------------------------------
# MAIN UI
# --------------------------------------------------------------------------
st.title("Quantum Whisper Chat")

# Role stays per-device (session_state), unlike the shared key/messages.
if "my_role" not in st.session_state:
    st.session_state.my_role = "Alice"
    
my_role = st.radio(
    "Select your identity on this device:",
    ["Alice", "Bob"],
    horizontal=True,
    key="my_role_radio",
)
st.session_state.my_role = my_role
st.markdown("---")


# Auto-refreshing chat log (requires Streamlit >= 1.37)
@st.fragment(run_every="2s")
def render_chat_log():
    if not shared_state["messages"]:
        st.caption("No messages yet. Send one below!")
    for msg in list(shared_state["messages"]):
        with st.chat_message("user" if msg["sender"] == "Alice" else "assistant"):
            st.markdown(f"**{msg['sender']}:** {msg['plaintext']}")
            st.caption(f"🔒 Ciphertext: {msg['cipher']}")


if shared_state["fernet_key"] is None:
    st.info("👈 Please negotiate a quantum key in the sidebar to unlock the communication channel.")
else:
    fernet = Fernet(shared_state["fernet_key"])
    render_chat_log()

    prompt = st.chat_input(f"Send a secret message as {st.session_state.my_role}...")
    if prompt:
        cipher = fernet.encrypt(prompt.encode("utf-8")).decode("utf-8")
        shared_state["messages"].append(
            {"sender": st.session_state.my_role, "plaintext": prompt, "cipher": cipher}
        )
        st.rerun()

def render_quantum_animation(eve_active):
    """Renders a CSS animation of qubits traveling over a quantum channel."""
    eve_html = ""
    if eve_active:
        eve_html = """
        <div style="position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); 
                    background: rgba(255, 0, 0, 0.2); border: 2px solid red; border-radius: 5px; 
                    padding: 5px 10px; color: red; font-weight: bold; z-index: 10; font-family: monospace;">
            👁️ EVE INTERCEPTING
        </div>
        """

    animation_html = f"""
    <style>
    .quantum-channel {{
        position: relative;
        width: 100%;
        height: 70px;
        background-color: #0e1117;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #333;
        display: flex;
        align-items: center;
        margin: 15px 0;
    }}
    .fiber-optic {{
        position: absolute;
        width: 100%;
        height: 2px;
        background: rgba(0, 255, 255, 0.3);
        box-shadow: 0 0 10px rgba(0, 255, 255, 0.5);
    }}
    .qubit {{
        position: absolute;
        width: 10px;
        height: 10px;
        background-color: #00ffff;
        border-radius: 50%;
        box-shadow: 0 0 15px 5px rgba(0, 255, 255, 0.8);
        animation: shoot 1.5s infinite linear;
    }}
    /* Create different colored qubits in superposition states */
    .qubit:nth-child(2) {{ animation-delay: 0.3s; background-color: #ff00ff; box-shadow: 0 0 15px 5px rgba(255, 0, 255, 0.8); }}
    .qubit:nth-child(3) {{ animation-delay: 0.7s; background-color: #ffff00; box-shadow: 0 0 15px 5px rgba(255, 255, 0, 0.8); }}
    .qubit:nth-child(4) {{ animation-delay: 1.1s; background-color: #00ff00; box-shadow: 0 0 15px 5px rgba(0, 255, 0, 0.8); }}
    
    @keyframes shoot {{
        0% {{ left: -20px; opacity: 0; }}
        10% {{ opacity: 1; }}
        90% {{ opacity: 1; }}
        100% {{ left: 100%; opacity: 0; }}
    }}
    .channel-labels {{
        width: 100%;
        display: flex;
        justify-content: space-between;
        padding: 0 15px;
        color: #ddd;
        font-family: monospace;
        font-weight: bold;
        z-index: 2;
    }}
    </style>
    
    <div class="quantum-channel">
        <div class="fiber-optic"></div>
        <div class="qubit"></div>
        <div class="qubit"></div>
        <div class="qubit"></div>
        <div class="qubit"></div>
        {eve_html}
        <div class="channel-labels">
            <span>Alice 💻</span>
            <span>💻 Bob</span>
        </div>
    </div>
    """
    st.markdown(animation_html, unsafe_allow_html=True)
