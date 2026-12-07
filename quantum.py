
import pennylane as qml
import numpy as np

N_QUBITS = 6
N_LAYERS = 7

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def quantum_circuit(params):

    for layer in range(N_LAYERS):

        for i in range(N_QUBITS):
            qml.RY(params[layer, i, 0], wires=i)
            qml.RZ(params[layer, i, 1], wires=i)

        for i in range(N_QUBITS):
            qml.CNOT(
                wires=[i, (i + 1) % N_QUBITS]
            )

    return qml.probs(wires=range(N_QUBITS))
