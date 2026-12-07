import pennylane as qml
import numpy as np

N_QUBITS = 6
N_LAYERS = 7

ENTANGLEMENT = "full"

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def quantum_circuit(params):

    for layer in range(N_LAYERS):

        for i in range(N_QUBITS):
            qml.RY(params[layer, i, 0], wires=i)
            qml.RZ(params[layer, i, 1], wires=i)

        if ENTANGLEMENT == "ring":
            for i in range(N_QUBITS):
                qml.CNOT(
                    wires=[i, (i + 1) % N_QUBITS]
                )

        elif ENTANGLEMENT == "full":
            for i in range(N_QUBITS):
                for j in range(i + 1, N_QUBITS):
                    qml.CNOT(wires=[i, j])

    return qml.probs(wires=range(N_QUBITS))


if __name__ == "__main__":
    params = np.random.uniform(
        0, np.pi, (N_LAYERS, N_QUBITS, 2)
    )

    print(qml.draw(quantum_circuit)(params))
    print(quantum_circuit(params))