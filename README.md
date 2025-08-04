# Neural Network-Based Inverter Output Stabilizer ⚡

This project simulates a voltage controller using a neural network to stabilize an inverter’s output around **231V**, especially under unstable solar/grid conditions. It includes simulation logic, model training, testing, and visualization in a single Python script.

## 📌 Features

- Neural network trained to control inverter output voltage
- Simulation of unstable input sources and grid loads
- Adaptive control to match 231V reference
- Visualization of voltage tracking performance
- Model save/load support (`model/trained_model.pth`)

## 🚧 Project Status

- ✅ Single-inverter simulation and neural controller complete
- 🔄 Multi-inverter coordination support: **coming soon**
- 🛰️ Future protocol integrations (MQTT/Modbus): **planned**

## 📁 Files

- `main.py`: Main logic — training, testing, control, simulation
- `model/trained_model.pth`: Trained neural network model (optional)
- `plots/voltage_plot.png`: Output graph from test phase
- `requirements.txt`: Python dependencies

## 🧪 Quick Start

1. Clone the repo:
   ```bash
   git clone https://github.com/Sunera1/Icaras.git
   cd neural-inverter-stabilizer
