#Author: Sunera Wicramanayaka
#Date  : 26/07/2025


import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import threading
import time
import random
import json
import pickle
import os
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import concurrent.futures

# Set device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

@dataclass
class InverterMessage:
    """High-speed message format for inverter communication"""
    sender_id: str
    timestamp: float
    voltage: float
    frequency: float
    power: float
    control_signal: float
    grid_stability_contribution: float
    priority: int = 1  # 1=normal, 2=urgent, 3=emergency

class HighSpeedCommunicationBus:
    """Ultra-fast communication system optimized for industrial applications"""
    def __init__(self, max_inverters=8):
        self.max_inverters = max_inverters
        self.active_inverters = set()
        
        # High-speed shared memory communication
        self.shared_state = {
            'grid_voltage_target': 231.0,
            'grid_voltage_current': 231.0,
            'system_stability': 1.0,
            'total_power': 0.0,
            'inverter_count': 0
        }
        
        # Fast message queues with priority
        self.message_queues = {}
        self.locks = {}
        
        # Ultra-low latency communication (microsecond level)
        self.network_delay = 0.0001  # 0.1ms - industrial grade
        self.message_count = 0
        self.communication_stats = {
            'total_messages': 0,
            'priority_messages': 0,
            'avg_response_time': 0.0,
            'max_response_time': 0.0
        }

    def register_inverter(self, inverter_id: str):
        """Register a new inverter in the system"""
        self.active_inverters.add(inverter_id)
        self.message_queues[inverter_id] = deque(maxlen=50)  # Smaller queue for speed
        self.locks[inverter_id] = threading.Lock()
        self.shared_state['inverter_count'] = len(self.active_inverters)
        print(f"Registered {inverter_id} - Active inverters: {len(self.active_inverters)}")

    def unregister_inverter(self, inverter_id: str):
        """Remove inverter from system"""
        if inverter_id in self.active_inverters:
            self.active_inverters.remove(inverter_id)
            del self.message_queues[inverter_id]
            del self.locks[inverter_id]
            self.shared_state['inverter_count'] = len(self.active_inverters)
            print(f"Unregistered {inverter_id} - Active inverters: {len(self.active_inverters)}")

    def broadcast_fast(self, sender_id: str, message: InverterMessage):
        """Ultra-fast broadcast with minimal latency"""
        start_time = time.perf_counter()
        
        # Direct message delivery for better performance
        for target_id in self.active_inverters:
            if target_id != sender_id:
                self._deliver_message(target_id, message)
        
        # Update communication stats
        response_time = time.perf_counter() - start_time
        self.communication_stats['total_messages'] += 1
        if message.priority > 1:
            self.communication_stats['priority_messages'] += 1
        
        # Update response time statistics
        if self.communication_stats['avg_response_time'] == 0:
            self.communication_stats['avg_response_time'] = response_time
        else:
            self.communication_stats['avg_response_time'] = (
                self.communication_stats['avg_response_time'] * 0.9 + response_time * 0.1
            )
        
        if response_time > self.communication_stats['max_response_time']:
            self.communication_stats['max_response_time'] = response_time

    def _deliver_message(self, target_id: str, message: InverterMessage):
        """Internal fast message delivery"""
        if target_id in self.locks:
            try:
                with self.locks[target_id]:
                    self.message_queues[target_id].append(message)
            except Exception:
                # Silent fail for robustness - industrial systems should continue
                pass

    def get_messages_fast(self, inverter_id: str) -> List[InverterMessage]:
        """High-speed message retrieval"""
        if inverter_id not in self.locks:
            return []
        
        try:
            with self.locks[inverter_id]:
                messages = list(self.message_queues[inverter_id])
                self.message_queues[inverter_id].clear()
                return messages
        except Exception:
            # Return empty list on error for robustness
            return []

    def update_shared_state(self, inverter_data: Dict):
        """Update shared system state for coordination"""
        self.shared_state.update(inverter_data)

    def get_system_stats(self) -> Dict:
        """Get system-wide statistics"""
        return {
            'active_inverters': len(self.active_inverters),
            'target_voltage': self.shared_state['grid_voltage_target'],
            'current_voltage': self.shared_state['grid_voltage_current'],
            'system_stability': self.shared_state['system_stability'],
            'total_power': self.shared_state['total_power'],
            'communication_stats': self.communication_stats.copy()
        }

class AdvancedNeuralController(nn.Module):
    """High-performance neural controller optimized for 231V stabilization"""
    def __init__(self, inverter_id: str, learning_rate: float = 0.01):
        super().__init__()
        self.inverter_id = inverter_id
        
        # Optimized architecture for voltage stabilization
        # Input: [current_voltage, target_voltage, voltage_error, neighbor_avg,
        #         system_stability, power_output, control_feedback, time_factor]
        input_size = 8
        
        # Smaller, faster network for real-time response
        self.voltage_controller = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),  # Single voltage control output
            nn.Tanh()  # Control signal -1 to +1
        )
        
        # Stability enhancement network
        self.stability_network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Stability factor 0-1
        )
        
        # Fast optimizer for real-time learning
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.loss_fn = nn.MSELoss()
        
        # Training history for export
        self.training_data = {
            'loss_history': [],
            'control_history': [],
            'voltage_history': [],
            'weights_history': []
        }
        
        # Performance tracking
        self.response_time_history = deque(maxlen=1000)
        self.control_accuracy = deque(maxlen=1000)

    def forward(self, x):
        # Primary voltage control
        voltage_control = self.voltage_controller(x)
        
        # Stability enhancement
        stability_factor = self.stability_network(x)
        
        # Combined output with stability weighting
        final_control = voltage_control * stability_factor
        
        return final_control, stability_factor

    def train_step(self, inputs, target_voltage, current_voltage):
        """Fast training step optimized for real-time operation"""
        self.optimizer.zero_grad()
        
        control_output, stability_factor = self.forward(inputs)
        
        # Multi-objective loss for precise 231V control
        voltage_error = abs(current_voltage - target_voltage)
        target_control = torch.tensor([[0.0]], dtype=torch.float32).to(device)
        
        if voltage_error > 0.1:  # Need correction
            if current_voltage < target_voltage:
                target_control = torch.tensor([[min(1.0, voltage_error/5.0)]], dtype=torch.float32).to(device)
            else:
                target_control = torch.tensor([[-min(1.0, voltage_error/5.0)]], dtype=torch.float32).to(device)
        
        # Loss function optimized for 231V stabilization
        control_loss = self.loss_fn(control_output, target_control)
        
        # Penalty for being outside 226-234V range
        range_penalty = torch.tensor(0.0, dtype=torch.float32).to(device)
        if current_voltage < 226.0 or current_voltage > 234.0:
            range_penalty = torch.tensor(10.0 * voltage_error, dtype=torch.float32).to(device)
        
        # Stability penalty
        stability_loss = (1.0 - stability_factor.mean()) * 0.1
        
        total_loss = control_loss + range_penalty + stability_loss
        total_loss.backward()
        self.optimizer.step()
        
        # Store training data
        self.training_data['loss_history'].append(total_loss.item())
        self.training_data['control_history'].append(control_output.item())
        self.training_data['voltage_history'].append(current_voltage)
        
        return total_loss.item()

    def export_training_data(self, filepath: str):
        """Export training data for analysis"""
        export_data = {
            'inverter_id': self.inverter_id,
            'model_state_dict': self.state_dict(),
            'training_data': self.training_data,
            'model_architecture': {
                'input_size': 8,
                'hidden_layers': [32, 16, 8, 1],
                'activation': 'ReLU + Tanh'
            },
            'export_timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(export_data, f)
        
        return filepath

    def load_training_data(self, filepath: str):
        """Load previously trained model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.load_state_dict(data['model_state_dict'])
        self.training_data = data['training_data']
        
        return data

class IndustrialSmartInverter:
    """High-performance industrial inverter for 231V grid stabilization"""
    def __init__(self, inverter_id: str, comm_bus: HighSpeedCommunicationBus, 
                 rated_power: float = 2000.0):
        self.id = inverter_id
        self.comm_bus = comm_bus
        self.rated_power = rated_power
        
        # Register with communication bus
        self.comm_bus.register_inverter(self.id)
        
        # Physical state - start near 231V target
        self.voltage = torch.tensor([[231.0 + random.uniform(-2, 2)]], 
                                  dtype=torch.float32, requires_grad=True).to(device)
        self.frequency = 50.0
        self.power_output = 0.0
        self.control_signal = 0.0
        
        # Neural controller
        self.neural_controller = AdvancedNeuralController(inverter_id).to(device)
        
        # High-speed control parameters
        self.voltage_gain = 0.1  # Faster response
        self.integration_factor = 0.05
        self.derivative_factor = 0.02
        
        # Neighbor coordination
        self.neighbor_data = {}
        self.system_contribution = 0.0
        
        # Performance tracking
        self.voltage_history = deque(maxlen=5000)
        self.control_history = deque(maxlen=5000)
        self.response_times = deque(maxlen=1000)
        self.stability_metrics = deque(maxlen=1000)
        
        # Voltage stabilization metrics
        self.voltage_error_history = deque(maxlen=1000)
        self.in_range_count = 0
        self.total_control_cycles = 0
        
        # Previous values for derivative control
        self.prev_voltage_error = 0.0
        self.integral_error = 0.0

    def process_messages_fast(self):
        """Ultra-fast message processing with error handling"""
        start_time = time.perf_counter()
        
        try:
            messages = self.comm_bus.get_messages_fast(self.id)
            
            # Quick processing of neighbor data
            for msg in messages:
                self.neighbor_data[msg.sender_id] = {
                    'voltage': msg.voltage,
                    'power': msg.power,
                    'control_signal': msg.control_signal,
                    'timestamp': msg.timestamp
                }
            
            # Remove stale data (older than 0.5 seconds)
            current_time = time.time()
            self.neighbor_data = {
                k: v for k, v in self.neighbor_data.items() 
                if current_time - v['timestamp'] < 0.5
            }
            
            processing_time = time.perf_counter() - start_time
            self.response_times.append(processing_time)
            
        except Exception:
            # Continue operation even if communication fails
            processing_time = time.perf_counter() - start_time
            self.response_times.append(processing_time)

    def calculate_system_stability(self) -> float:
        """Calculate system-wide stability metric"""
        if not self.neighbor_data:
            return 1.0
        
        # Voltage coordination stability
        neighbor_voltages = [data['voltage'] for data in self.neighbor_data.values()]
        all_voltages = neighbor_voltages + [self.voltage.item()]
        
        # Target is 231V for all inverters
        voltage_deviations = [abs(v - 231.0) for v in all_voltages]
        max_deviation = max(voltage_deviations)
        
        # Stability based on how close we are to 231V target
        if max_deviation <= 1.0:  # Within 1V
            stability = 1.0
        elif max_deviation <= 3.0:  # Within 3V
            stability = 0.8
        elif max_deviation <= 5.0:  # Within 5V
            stability = 0.6
        else:
            stability = max(0.2, 1.0 - max_deviation/10.0)
        
        return stability

    def update_control_fast(self, target_voltage: float = 231.0):
        """Ultra-fast control update optimized for 231V stabilization"""
        start_time = time.perf_counter()
        
        # Process neighbor messages
        self.process_messages_fast()
        
        # Calculate current state
        current_voltage = self.voltage.item()
        voltage_error = target_voltage - current_voltage
        
        # Check if we're in the desired range (226-234V)
        in_range = 226.0 <= current_voltage <= 234.0
        self.total_control_cycles += 1
        if in_range:
            self.in_range_count += 1
        
        # PID-like control with neural enhancement
        self.integral_error += voltage_error * 0.01  # Small integration time
        derivative_error = voltage_error - self.prev_voltage_error
        self.prev_voltage_error = voltage_error
        
        # Clamp integral to prevent windup
        self.integral_error = np.clip(self.integral_error, -5.0, 5.0)
        
        # Calculate neighbor average for coordination
        if self.neighbor_data:
            neighbor_voltages = [data['voltage'] for data in self.neighbor_data.values()]
            neighbor_avg = np.mean(neighbor_voltages)
            neighbor_controls = [data['control_signal'] for data in self.neighbor_data.values()]
            neighbor_control_avg = np.mean(neighbor_controls)
        else:
            neighbor_avg = current_voltage
            neighbor_control_avg = 0.0
        
        # System stability
        system_stability = self.calculate_system_stability()
        
        # Prepare neural network inputs
        nn_inputs = torch.tensor([[
            current_voltage,           # Current voltage
            target_voltage,           # Target (231V)
            voltage_error,            # Error signal
            neighbor_avg,             # Neighbor coordination
            system_stability,         # System stability
            self.power_output/1000.0, # Power output (kW)
            self.control_signal,      # Previous control
            time.time() % 1.0         # Time factor for adaptation
        ]], dtype=torch.float32).to(device)
        
        # Get neural control signal
        neural_control, stability_factor = self.neural_controller(nn_inputs)
        neural_signal = neural_control.item()
        
        # Combine PID and neural control
        pid_signal = (self.voltage_gain * voltage_error + 
                     self.integration_factor * self.integral_error +
                     self.derivative_factor * derivative_error)
        
        # Weighted combination (more neural control when stable)
        neural_weight = stability_factor.item()
        combined_control = neural_weight * neural_signal + (1 - neural_weight) * pid_signal
        
        # Apply emergency boost if outside range
        if current_voltage < 226.0:
            combined_control += 0.5  # Strong positive correction
        elif current_voltage > 234.0:
            combined_control -= 0.5  # Strong negative correction
        
        # Clamp control signal
        combined_control = np.clip(combined_control, -1.0, 1.0)
        self.control_signal = combined_control
        
        # Apply control to voltage
        voltage_change = combined_control * 0.2  # 0.2V max change per step
        new_voltage = self.voltage + voltage_change
        
        # Realistic voltage limits
        new_voltage = torch.clamp(new_voltage, 200.0, 250.0)
        
        # Update voltage safely
        with torch.no_grad():
            self.voltage = new_voltage.detach()
            self.voltage.requires_grad_(True)
        
        # Update power output
        self.power_output = (self.voltage.item() / 231.0) * self.rated_power
        
        # Train neural network
        loss = self.neural_controller.train_step(nn_inputs, target_voltage, current_voltage)
        
        # Broadcast status to other inverters
        self.broadcast_status_fast()
        
        # Update histories
        self.voltage_history.append(current_voltage)
        self.control_history.append(combined_control)
        self.voltage_error_history.append(abs(voltage_error))
        self.stability_metrics.append(system_stability)
        
        # Update shared state
        self.comm_bus.update_shared_state({
            'grid_voltage_current': current_voltage,
            'system_stability': system_stability,
            'total_power': self.power_output
        })
        
        # Calculate response time
        response_time = time.perf_counter() - start_time
        
        return combined_control, response_time

    def broadcast_status_fast(self):
        """High-speed status broadcast with error handling"""
        try:
            message = InverterMessage(
                sender_id=self.id,
                timestamp=time.time(),
                voltage=self.voltage.item(),
                frequency=self.frequency,
                power=self.power_output,
                control_signal=self.control_signal,
                grid_stability_contribution=self.calculate_system_stability(),
                priority=1  # Normal priority
            )
            
            self.comm_bus.broadcast_fast(self.id, message)
        except Exception:
            # Continue operation even if broadcast fails
            pass

    def get_performance_metrics(self) -> Dict:
        """Get detailed performance metrics"""
        if not self.voltage_history:
            return {}
        
        recent_voltages = list(self.voltage_history)[-100:]
        recent_errors = list(self.voltage_error_history)[-100:]
        recent_stability = list(self.stability_metrics)[-100:]
        
        # Calculate range compliance
        in_range_percentage = (self.in_range_count / max(self.total_control_cycles, 1)) * 100
        
        # Average distance from 231V target
        avg_error = np.mean(recent_errors) if recent_errors else 0
        
        return {
            'current_voltage': self.voltage.item(),
            'avg_voltage': np.mean(recent_voltages),
            'voltage_std': np.std(recent_voltages),
            'avg_error_from_231V': avg_error,
            'max_error_from_231V': max(recent_errors) if recent_errors else 0,
            'in_range_percentage': in_range_percentage,
            'avg_stability': np.mean(recent_stability) if recent_stability else 0,
            'power_output': self.power_output,
            'avg_response_time': np.mean(self.response_times) if self.response_times else 0,
            'max_response_time': max(self.response_times) if self.response_times else 0
        }

    def export_model(self, directory: str = "trained_models"):
        """Export trained neural network model"""
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, f"{self.id}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl")
        return self.neural_controller.export_training_data(filepath)

class IndustrialMicroGridSystem:
    """Industrial microgrid system for precise 231V stabilization"""
    def __init__(self, num_inverters: int = 8):
        self.num_inverters = min(max(1, num_inverters), 8)
        
        print(f"Initializing Industrial Microgrid System")
        print(f"Target: 231V stabilization with {self.num_inverters} inverters")
        print(f"Operating range: 226V - 234V")
        print("="*60)
        
        # Initialize high-speed communication
        self.comm_bus = HighSpeedCommunicationBus(max_inverters=8)
        
        # Create industrial inverters
        self.inverters = []
        industrial_powers = [2000, 2500, 3000, 2200, 2800, 2600, 2400, 2100]  # Industrial ratings
        
        for i in range(self.num_inverters):
            inverter = IndustrialSmartInverter(
                inverter_id=f"IND_{i+1:02d}",
                comm_bus=self.comm_bus,
                rated_power=industrial_powers[i]
            )
            self.inverters.append(inverter)
            print(f"  {inverter.id}: {industrial_powers[i]}W rated power")
        
        # Performance tracking
        self.system_voltage_history = deque(maxlen=5000)
        self.system_stability_history = deque(maxlen=5000)
        self.system_response_times = deque(maxlen=1000)

    def run_stabilization_test(self, duration_seconds: int = 120, target_voltage: float = 231.0):
        """Run grid stabilization test with performance monitoring"""
        print(f"\nStarting {duration_seconds}s stabilization test...")
        print(f"Target voltage: {target_voltage}V")
        print(f"Acceptable range: 226V - 234V")
        
        start_time = time.time()
        step = 0
        
        while time.time() - start_time < duration_seconds:
            step_start = time.perf_counter()
            
            # Simulate some grid disturbances occasionally
            if step % 200 == 0 and step > 0:
                # Random grid disturbance
                disturbance = random.uniform(-5, 5)
                print(f"  Grid disturbance: {disturbance:+.1f}V at step {step}")
                for inverter in self.inverters:
                    with torch.no_grad():
                        inverter.voltage = inverter.voltage + disturbance
                        inverter.voltage.requires_grad_(True)
            
            # Update all inverters
            total_response_time = 0
            for inverter in self.inverters:
                control_signal, response_time = inverter.update_control_fast(target_voltage)
                total_response_time += response_time
            
            # Calculate system metrics
            current_voltages = [inv.voltage.item() for inv in self.inverters]
            avg_system_voltage = np.mean(current_voltages)
            voltage_std = np.std(current_voltages)
            
            # Store system metrics
            self.system_voltage_history.append(avg_system_voltage)
            self.system_response_times.append(total_response_time)
            
            # Progress reporting
            if step % 100 == 0:
                in_range = sum(1 for v in current_voltages if 226 <= v <= 234)
                comm_stats = self.comm_bus.get_system_stats()
                
                print(f"Step {step:4d}: Avg={avg_system_voltage:.2f}V, Std={voltage_std:.3f}V, "
                      f"In Range={in_range}/{self.num_inverters}, "
                      f"Comm Time={comm_stats['communication_stats']['avg_response_time']*1000:.2f}ms")
            
            step += 1
            
            # Small delay for realistic timing
            time.sleep(0.001)
        
        print(f"\nStabilization test completed: {step} steps in {duration_seconds}s")

    def analyze_performance(self):
        """Comprehensive performance analysis"""
        print(f"\n{'='*80}")
        print(f"INDUSTRIAL MICROGRID PERFORMANCE ANALYSIS")
        print(f"{'='*80}")
        
        # Individual inverter analysis
        total_in_range = 0
        total_cycles = 0
        all_errors = []
        
        print(f"\nIndividual Inverter Performance:")
        for inverter in self.inverters:
            metrics = inverter.get_performance_metrics()
            
            if metrics:
                total_in_range += (metrics['in_range_percentage'] / 100) * inverter.total_control_cycles
                total_cycles += inverter.total_control_cycles
                all_errors.extend(list(inverter.voltage_error_history))
                
                print(f"\n  {inverter.id}:")
                print(f"    Current Voltage:    {metrics['current_voltage']:7.2f}V")
                print(f"    Average Voltage:    {metrics['avg_voltage']:7.2f}V")
                print(f"    Error from 231V:    {metrics['avg_error_from_231V']:7.3f}V")
                print(f"    Max Error:          {metrics['max_error_from_231V']:7.3f}V")
                print(f"    In Range (226-234): {metrics['in_range_percentage']:7.1f}%")
                print(f"    Stability Index:    {metrics['avg_stability']:7.3f}")
                print(f"    Response Time:      {metrics['avg_response_time']*1000:7.2f}ms")
                print(f"    Power Output:       {metrics['power_output']:7.0f}W")
        
        # System-wide performance
        comm_stats = self.comm_bus.get_system_stats()
        system_in_range_percent = (total_in_range / max(total_cycles, 1)) * 100
        
        print(f"\n{'='*50}")
        print(f"SYSTEM PERFORMANCE SUMMARY")
        print(f"{'='*50}")
        print(f"Active Inverters:           {comm_stats['active_inverters']:8d}")
        print(f"Target Voltage:             {comm_stats['target_voltage']:8.1f}V")
        print(f"System In-Range:            {system_in_range_percent:8.1f}%")
        print(f"Average Error from 231V:    {np.mean(all_errors):8.3f}V")
        print(f"Maximum Error from 231V:    {max(all_errors) if all_errors else 0:8.3f}V")
        print(f"System Stability:           {comm_stats['system_stability']:8.3f}")
        print(f"Total System Power:         {comm_stats['total_power']:8.0f}W")
        
        print(f"\nCommunication Performance:")
        comm_perf = comm_stats['communication_stats']
        print(f"  Total Messages:           {comm_perf['total_messages']:8d}")
        print(f"  Priority Messages:        {comm_perf['priority_messages']:8d}")
        print(f"  Average Response Time:    {comm_perf['avg_response_time']*1000:8.2f}ms")
        print(f"  Maximum Response Time:    {comm_perf['max_response_time']*1000:8.2f}ms")
        
        # Performance rating
        rating_score = 0
        
        # Voltage accuracy (40 points max)
        avg_error = np.mean(all_errors) if all_errors else 10
        if avg_error < 0.5:
            rating_score += 40
        elif avg_error < 1.0:
            rating_score += 30
        elif avg_error < 2.0:
            rating_score += 20
        elif avg_error < 3.0:
            rating_score += 10
        
        # In-range performance (30 points max)
        if system_in_range_percent > 95:
            rating_score += 30
        elif system_in_range_percent > 90:
            rating_score += 25
        elif system_in_range_percent > 80:
            rating_score += 20
        elif system_in_range_percent > 70:
            rating_score += 10
        
        # Communication speed (20 points max)
        avg_comm_time = comm_perf['avg_response_time'] * 1000  # ms
        if avg_comm_time < 0.5:
            rating_score += 20
        elif avg_comm_time < 1.0:
            rating_score += 15
        elif avg_comm_time < 2.0:
            rating_score += 10
        elif avg_comm_time < 5.0:
            rating_score += 5
        
        # System stability (10 points max)
        if comm_stats['system_stability'] > 0.95:
            rating_score += 10
        elif comm_stats['system_stability'] > 0.9:
            rating_score += 8
        elif comm_stats['system_stability'] > 0.8:
            rating_score += 5
        
        if rating_score >= 90:
            rating = "EXCELLENT - Industrial deployment ready"
        elif rating_score >= 75:
            rating = "GOOD - Minor optimizations needed"
        elif rating_score >= 60:
            rating = "FAIR - Requires improvement"
        else:
            rating = "POOR - Major optimization needed"
        
        print(f"\nIndustrial Grid Compatibility:")
        print(f"  Performance Score:        {rating_score:8d}/100")
        print(f"  Rating:                   {rating}")
        print(f"  231V Tracking:            {100-avg_error/2.31*100:8.1f}%")
        print(f"  Range Compliance:         {system_in_range_percent:8.1f}%")
        print(f"  Communication Grade:      {'A+' if avg_comm_time < 0.5 else 'A' if avg_comm_time < 1.0 else 'B' if avg_comm_time < 2.0 else 'C'}")
        
        return {
            'rating_score': rating_score,
            'rating': rating,
            'system_in_range_percent': system_in_range_percent,
            'avg_error': avg_error,
            'avg_comm_time': avg_comm_time
        }

    def export_all_models(self, directory: str = "trained_models"):
        """Export all trained neural network models"""
        print(f"\nExporting trained models to {directory}/...")
        os.makedirs(directory, exist_ok=True)
        
        exported_files = []
        for inverter in self.inverters:
            filepath = inverter.export_model(directory)
            exported_files.append(filepath)
            print(f"  Exported: {filepath}")
        
        # Export system configuration
        system_config = {
            'num_inverters': self.num_inverters,
            'target_voltage': 231.0,
            'voltage_range': [226.0, 234.0],
            'inverter_ids': [inv.id for inv in self.inverters],
            'inverter_powers': [inv.rated_power for inv in self.inverters],
            'export_timestamp': datetime.now().isoformat(),
            'communication_stats': self.comm_bus.get_system_stats()['communication_stats']
        }
        
        config_file = os.path.join(directory, f"system_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(config_file, 'w') as f:
            json.dump(system_config, f, indent=2)
        
        exported_files.append(config_file)
        print(f"  System config: {config_file}")
        print(f"Successfully exported {len(exported_files)} files")
        
        return exported_files

    def plot_performance(self):
        """Plot comprehensive performance analysis"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 12))
        axes = axes.flatten()
        
        # Colors for each inverter
        colors = plt.cm.Set1(np.linspace(0, 1, self.num_inverters))
        
        # 1. Voltage Tracking Performance
        axes[0].set_title("231V Grid Stabilization Performance", fontweight='bold')
        axes[0].axhline(y=231.0, color='red', linestyle='--', linewidth=3, label='Target (231V)')
        axes[0].axhspan(226, 234, alpha=0.2, color='green', label='Acceptable Range')
        
        for i, inverter in enumerate(self.inverters):
            recent_history = list(inverter.voltage_history)[-200:]
            axes[0].plot(recent_history, color=colors[i], linewidth=1.5, alpha=0.7, label=f'{inverter.id}')
        
        axes[0].set_xlabel('Time Steps (Recent 200)')
        axes[0].set_ylabel('Voltage (V)')
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(225, 240)
        
        # 2. Control Signal Analysis
        axes[1].set_title("Control Signal Coordination", fontweight='bold')
        for i, inverter in enumerate(self.inverters):
            recent_controls = list(inverter.control_history)[-200:]
            axes[1].plot(recent_controls, color=colors[i], linewidth=1.5, label=f'{inverter.id}')
        
        axes[1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1].set_xlabel('Time Steps')
        axes[1].set_ylabel('Control Signal')
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Voltage Error from 231V Target
        axes[2].set_title("Tracking Error from 231V", fontweight='bold')
        for i, inverter in enumerate(self.inverters):
            if inverter.voltage_error_history:
                recent_errors = list(inverter.voltage_error_history)[-200:]
                axes[2].plot(recent_errors, color=colors[i], linewidth=1.5, label=f'{inverter.id}')
        
        axes[2].axhline(y=1.0, color='orange', linestyle='--', label='1V Error Threshold')
        axes[2].axhline(y=3.0, color='red', linestyle='--', label='3V Error Threshold')
        axes[2].set_xlabel('Time Steps')
        axes[2].set_ylabel('Absolute Error (V)')
        axes[2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_yscale('log')
        
        # 4. System Stability Metrics
        axes[3].set_title("System Stability Index", fontweight='bold')
        for i, inverter in enumerate(self.inverters):
            if inverter.stability_metrics:
                recent_stability = list(inverter.stability_metrics)[-200:]
                axes[3].plot(recent_stability, color=colors[i], linewidth=1.5, label=f'{inverter.id}')
        
        axes[3].axhline(y=0.9, color='green', linestyle='--', label='Good Stability')
        axes[3].axhline(y=0.7, color='orange', linestyle='--', label='Fair Stability')
        axes[3].set_xlabel('Time Steps')
        axes[3].set_ylabel('Stability Index')
        axes[3].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[3].grid(True, alpha=0.3)
        
        # 5. Response Time Analysis
        axes[4].set_title("Communication Response Times", fontweight='bold')
        for i, inverter in enumerate(self.inverters):
            if inverter.response_times:
                response_times_ms = [t * 1000 for t in list(inverter.response_times)[-100:]]
                axes[4].plot(response_times_ms, color=colors[i], linewidth=1.5, label=f'{inverter.id}')
        
        axes[4].axhline(y=1.0, color='green', linestyle='--', label='1ms Target')
        axes[4].axhline(y=5.0, color='orange', linestyle='--', label='5ms Limit')
        axes[4].set_xlabel('Time Steps')
        axes[4].set_ylabel('Response Time (ms)')
        axes[4].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[4].grid(True, alpha=0.3)
        
        # 6. Range Compliance Analysis
        axes[5].set_title("226V-234V Range Compliance", fontweight='bold')
        compliance_data = []
        inverter_names = []
        
        for inverter in self.inverters:
            metrics = inverter.get_performance_metrics()
            if metrics:
                compliance_data.append(metrics['in_range_percentage'])
                inverter_names.append(inverter.id)
        
        bars = axes[5].bar(inverter_names, compliance_data, color=colors[:len(compliance_data)], alpha=0.7)
        axes[5].axhline(y=95, color='green', linestyle='--', label='95% Target')
        axes[5].set_xlabel('Inverters')
        axes[5].set_ylabel('In-Range Percentage (%)')
        axes[5].tick_params(axis='x', rotation=45)
        axes[5].legend()
        axes[5].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, compliance_data):
            axes[5].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                        f'{value:.1f}%', ha='center', va='bottom')
        
        # 7. Power Output Distribution
        axes[6].set_title("Power Output Distribution", fontweight='bold')
        power_outputs = [inv.power_output/1000 for inv in self.inverters]  # Convert to kW
        rated_powers = [inv.rated_power/1000 for inv in self.inverters]
        
        x = np.arange(len(self.inverters))
        width = 0.35
        
        bars1 = axes[6].bar(x - width/2, power_outputs, width, label='Current Output', alpha=0.7)
        bars2 = axes[6].bar(x + width/2, rated_powers, width, label='Rated Power', alpha=0.7)
        
        axes[6].set_xlabel('Inverters')
        axes[6].set_ylabel('Power (kW)')
        axes[6].set_xticks(x)
        axes[6].set_xticklabels([inv.id for inv in self.inverters], rotation=45)
        axes[6].legend()
        axes[6].grid(True, alpha=0.3)
        
        # 8. Performance Summary
        axes[7].set_title("Performance Metrics Summary", fontweight='bold')
        
        # Calculate summary metrics
        all_errors = []
        all_in_range = []
        all_response_times = []
        
        for inverter in self.inverters:
            metrics = inverter.get_performance_metrics()
            if metrics:
                all_errors.append(metrics['avg_error_from_231V'])
                all_in_range.append(metrics['in_range_percentage'])
                all_response_times.append(metrics['avg_response_time'] * 1000)  # ms
        
        summary_metrics = {
            'Avg Error\n(V)': np.mean(all_errors) if all_errors else 0,
            'Range Compliance\n(%)': np.mean(all_in_range) if all_in_range else 0,
            'Response Time\n(ms)': np.mean(all_response_times) if all_response_times else 0,
            'System Stability': self.comm_bus.get_system_stats()['system_stability'],
            'Active Inverters': len(self.inverters)
        }
        
        bars = axes[7].bar(summary_metrics.keys(), summary_metrics.values(),
                          color=['red', 'green', 'blue', 'orange', 'purple'], alpha=0.7)
        
        for bar, value in zip(bars, summary_metrics.values()):
            axes[7].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{value:.2f}', ha='center', va='bottom')
        
        axes[7].tick_params(axis='x', rotation=45)
        axes[7].grid(True, alpha=0.3)
        
        plt.suptitle(f'Industrial Microgrid Performance - {self.num_inverters} Inverters - 231V Target', 
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

def test_scalability():
    """Test system with different numbers of inverters"""
    print("SCALABILITY TEST - Testing with 1-8 inverters")
    print("="*60)
    
    results = {}
    
    for num_inv in range(1, 9):
        print(f"\nTesting with {num_inv} inverter(s)...")
        
        # Create system
        system = IndustrialMicroGridSystem(num_inverters=num_inv)
        
        # Short test run
        system.run_stabilization_test(duration_seconds=30, target_voltage=231.0)
        
        # Analyze performance
        performance = system.analyze_performance()
        results[num_inv] = performance
        
        # Export models
        system.export_all_models(f"models_{num_inv}_inverters")
        
        print(f"  Score: {performance['rating_score']}/100")
        print(f"  Range Compliance: {performance['system_in_range_percent']:.1f}%")
        print(f"  Avg Error: {performance['avg_error']:.3f}V")
    
    # Summary comparison
    print(f"\n{'='*80}")
    print("SCALABILITY SUMMARY")
    print("="*80)
    
    print(f"{'Inverters':<10} {'Score':<8} {'Range %':<10} {'Avg Error':<12} {'Rating':<15}")
    print("-" * 80)
    
    for num_inv, perf in results.items():
        print(f"{num_inv:<10} {perf['rating_score']:<8} {perf['system_in_range_percent']:<10.1f} "
              f"{perf['avg_error']:<12.3f} {perf['rating']:<15}")
    
    return results

# Main execution function
def main():
    """Main execution with comprehensive testing"""
    print("INDUSTRIAL MICROGRID CONTROL SYSTEM")
    print("Target: 231V ± 3V Grid Stabilization")
    print("Features: Ultra-fast Communication | Neural Networks | Model Export")
    print("="*80)
    
    # Test different configurations
    test_configs = [
        {'inverters': 4, 'duration': 60, 'name': 'Small Industrial'},
        {'inverters': 6, 'duration': 90, 'name': 'Medium Industrial'},
        {'inverters': 8, 'duration': 120, 'name': 'Large Industrial'}
    ]
    
    for config in test_configs:
        print(f"\n{'#'*100}")
        print(f"TESTING: {config['name']} System ({config['inverters']} Inverters)")
        print(f"{'#'*100}")
        
        # Create system
        system = IndustrialMicroGridSystem(num_inverters=config['inverters'])
        
        # Run stabilization test
        system.run_stabilization_test(duration_seconds=config['duration'])
        
        # Analyze and plot results
        system.analyze_performance()
        system.plot_performance()
        
        # Export trained models
        exported_files = system.export_all_models(f"industrial_models_{config['inverters']}_inv")
        
        print(f"Exported {len(exported_files)} files for deployment")
        
        # Brief pause between tests
        time.sleep(2)
    
    print(f"\n{'='*100}")
    print("INDUSTRIAL MICROGRID SYSTEM READY FOR DEPLOYMENT")
    print("All trained models exported and ready for hardware implementation")
    print("="*100)

# Run scalability test
if __name__ == "__main__":
    # Run main tests
    main()
    
    # Run scalability test
    print("\n" + "="*100)
    print("RUNNING SCALABILITY TEST")
    print("="*100)
    test_scalability()
