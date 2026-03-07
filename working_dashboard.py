#!/usr/bin/env python3
"""
QSFL-CAAD API Server
Serves the REST API and Socket.IO backend for the React frontend.
React app runs at http://localhost:3000
"""
import json
import time
import threading
from datetime import datetime
import numpy as np

from flask import Flask, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS

class WorkingDashboard:
    """Working QSFL-CAAD Dashboard."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'qsfl_caad_dashboard'
        CORS(self.app)  # Enable CORS for all routes
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        # Dashboard data
        self.dashboard_data = {
            'clients': {},
            'metrics': {
                'timestamps': [],
                'anomaly_scores': {},
                'reputation_scores': {},
                'model_accuracy': [],
                'security_events': []
            },
            'system_status': 'stopped',
            'current_round': 0
        }
        
        self.config = {
            'anomaly_threshold': 0.6,
            'update_interval': 2.0
        }
        
        self.monitoring_active = False
        
        self.setup_demo_clients()
        self.setup_routes()
        self.setup_websockets()
    
    def setup_demo_clients(self):
        """Setup demonstration clients with realistic metadata."""
        client_configs = [
            ('honest_client_1', 'honest', {'city': 'New York', 'country': 'USA', 'lat': 40.71, 'lng': -74.00}),
            ('honest_client_2', 'honest', {'city': 'London', 'country': 'UK', 'lat': 51.50, 'lng': -0.12}),
            ('honest_client_3', 'honest', {'city': 'Tokyo', 'country': 'Japan', 'lat': 35.67, 'lng': 139.65}),
            ('malicious_client_1', 'malicious', {'city': 'Unknown', 'country': 'Unknown', 'lat': 0.0, 'lng': 0.0}),
            ('malicious_client_2', 'malicious', {'city': 'Unknown', 'country': 'Unknown', 'lat': 0.0, 'lng': 0.0}),
        ]

        for client_id, client_type, location in client_configs:
            self.dashboard_data['clients'][client_id] = {
                'type': client_type,
                'status': 'active',
                'reputation': 1.0,
                'last_anomaly_score': 0.0,
                'updates_sent': 0,
                'quarantined': False,
                'location': location,
                'model_accuracy': 0.0,
                'last_round': 0,
                'last_update': datetime.now().isoformat(),
                'created_at': datetime.now().isoformat(),
                'capabilities': ['High Performance Computing'] if client_type == 'honest' else [],
                'description': f'Demo {client_type} client',
            }
    
    def setup_routes(self):
        """Setup Flask routes."""

        @self.app.route('/')
        def health():
            """Health check — React app runs at http://localhost:3000"""
            return jsonify({
                'status': 'ok',
                'service': 'QSFL-CAAD API Server',
                'system_status': self.dashboard_data['system_status'],
                'current_round': self.dashboard_data['current_round'],
                'client_count': len(self.dashboard_data['clients']),
                'react_app': 'http://localhost:3000',
            })

        @self.app.route('/api/shap/<client_id>', methods=['GET'])
        def api_get_shap(client_id):
            """Return SHAP explanation for a specific client."""
            if client_id not in self.dashboard_data['clients']:
                return jsonify({'error': 'Client not found'}), 404
            client = self.dashboard_data['clients'][client_id]
            shap_data = client.get('shap_explanation')
            if not shap_data:
                return jsonify({'error': 'No SHAP data available yet. Start the system first.'}), 404
            return jsonify(shap_data)

        @self.app.route('/')
        def dashboard():
            return render_template_string(DASHBOARD_HTML)
        
        @self.app.route('/api/dashboard_data')
        def api_dashboard_data():
            return jsonify(self.dashboard_data)
        
        @self.app.route('/api/control/<action>', methods=['POST'])
        def api_control(action):
            if action == 'start':
                self.start_monitoring()
                return jsonify({'status': 'started'})
            elif action == 'stop':
                self.stop_monitoring()
                return jsonify({'status': 'stopped'})
            elif action == 'reset':
                self.reset_system()
                return jsonify({'status': 'reset'})
            elif action == 'pause':
                self.monitoring_active = False
                self.dashboard_data['system_status'] = 'paused'
                return jsonify({'status': 'paused'})
            else:
                return jsonify({'error': 'Unknown action'}), 400
        
        @self.app.route('/api/clients', methods=['GET'])
        def api_get_clients():
            return jsonify(self.dashboard_data['clients'])
        
        @self.app.route('/api/clients', methods=['POST'])
        def api_add_client():
            try:
                data = request.get_json()
                
                # Validate required fields
                if not data or 'name' not in data:
                    return jsonify({'error': 'Client name is required'}), 400
                
                client_id = data['name']
                
                # Check if client already exists
                if client_id in self.dashboard_data['clients']:
                    return jsonify({'error': 'Client already exists'}), 409
                
                # Create new client
                new_client = {
                    'type': data.get('type', 'honest'),
                    'status': 'active',
                    'reputation': 1.0,
                    'last_anomaly_score': 0.0,
                    'updates_sent': 0,
                    'quarantined': False,
                    'location': data.get('location', {'city': 'Unknown', 'country': 'Unknown'}),
                    'description': data.get('description', ''),
                    'capabilities': data.get('capabilities', []),
                    'created_at': datetime.now().isoformat(),
                    'last_update': datetime.now().isoformat(),
                    'model_accuracy': 0.0,
                    'last_round': 0
                }
                
                # Add client to dashboard data
                self.dashboard_data['clients'][client_id] = new_client
                
                # Initialize metrics for new client
                self.dashboard_data['metrics']['anomaly_scores'][client_id] = []
                self.dashboard_data['metrics']['reputation_scores'][client_id] = []
                
                # Broadcast update
                self.socketio.emit('dashboard_update', self.dashboard_data)
                self.broadcast_message(f"âœ… New client added: {client_id}", "success")
                
                return jsonify({'message': 'Client added successfully', 'client': new_client}), 201
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/clients/<client_id>', methods=['DELETE'])
        def api_delete_client(client_id):
            try:
                if client_id not in self.dashboard_data['clients']:
                    return jsonify({'error': 'Client not found'}), 404
                
                # Remove client
                del self.dashboard_data['clients'][client_id]
                
                # Remove client metrics
                if client_id in self.dashboard_data['metrics']['anomaly_scores']:
                    del self.dashboard_data['metrics']['anomaly_scores'][client_id]
                if client_id in self.dashboard_data['metrics']['reputation_scores']:
                    del self.dashboard_data['metrics']['reputation_scores'][client_id]
                
                # Broadcast update
                self.socketio.emit('dashboard_update', self.dashboard_data)
                self.broadcast_message(f"ðŸ—‘ï¸ Client removed: {client_id}", "info")
                
                return jsonify({'message': 'Client deleted successfully'}), 200
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/clients/<client_id>/quarantine', methods=['POST'])
        def api_quarantine_client(client_id):
            try:
                if client_id not in self.dashboard_data['clients']:
                    return jsonify({'error': 'Client not found'}), 404
                
                client = self.dashboard_data['clients'][client_id]
                client['quarantined'] = not client['quarantined']
                
                action = "quarantined" if client['quarantined'] else "unquarantined"
                
                # Create security event
                self.create_security_event(client_id, 'manual_quarantine', client['last_anomaly_score'])
                
                # Broadcast update
                self.socketio.emit('dashboard_update', self.dashboard_data)
                self.broadcast_message(f"âš ï¸ Client {client_id} {action}", "warning")
                
                return jsonify({'message': f'Client {action} successfully', 'quarantined': client['quarantined']}), 200
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/login', methods=['POST'])
        def api_login():
            """Validate credentials and return a token for the React frontend."""
            try:
                data = request.get_json() or {}
                email = data.get('email', '')
                password = data.get('password', '')

                # Demo user credentials matching the React AuthContext
                DEMO_USERS = {
                    'admin@qsfl-caad.com': {
                        'password': 'admin123',
                        'name': 'Dr. Sarah Chen',
                        'role': 'Administrator',
                        'permissions': ['read', 'write', 'admin', 'manage_clients', 'system_control'],
                    },
                    'security@qsfl-caad.com': {
                        'password': 'security123',
                        'name': 'Alex Rodriguez',
                        'role': 'Security Analyst',
                        'permissions': ['read', 'write', 'security_analysis', 'manage_clients'],
                    },
                    'researcher@qsfl-caad.com': {
                        'password': 'research123',
                        'name': 'Dr. Emily Watson',
                        'role': 'Data Scientist',
                        'permissions': ['read', 'analytics', 'research'],
                    },
                }

                user = DEMO_USERS.get(email)
                if not user or user['password'] != password:
                    return jsonify({'error': 'Invalid credentials'}), 401

                import base64, json as _json
                payload = _json.dumps({
                    'userId': email,
                    'email': email,
                    'role': user['role'],
                    'exp': int(time.time()) + 86400,
                })
                token = f"header.{base64.b64encode(payload.encode()).decode()}.signature"

                return jsonify({
                    'token': token,
                    'user': {
                        'id': email,
                        'name': user['name'],
                        'email': email,
                        'role': user['role'],
                        'permissions': user['permissions'],
                    }
                }), 200

            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/clients/<client_id>/reset-reputation', methods=['POST'])
        def api_reset_reputation(client_id):
            try:
                if client_id not in self.dashboard_data['clients']:
                    return jsonify({'error': 'Client not found'}), 404

                self.dashboard_data['clients'][client_id]['reputation'] = 1.0
                self.dashboard_data['clients'][client_id]['last_anomaly_score'] = 0.0

                self.socketio.emit('dashboard_update', self.dashboard_data)
                self.broadcast_message(f"â™»ï¸ Reputation reset for {client_id}", "info")

                return jsonify({'message': 'Reputation reset successfully'}), 200
            except Exception as e:
                return jsonify({'error': str(e)}), 500

        @self.app.route('/api/simulate_attack', methods=['POST'])
        def api_simulate_attack():
            try:
                data = request.get_json() or {}
                attack_type = data.get('type', 'model_poisoning')
                intensity = data.get('intensity', 'medium')
                
                # Find malicious clients or create one
                malicious_clients = [cid for cid, client in self.dashboard_data['clients'].items() 
                                   if client['type'] == 'malicious' and not client['quarantined']]
                
                if not malicious_clients:
                    # Create a temporary malicious client for the attack
                    attack_client_id = f"attacker_{int(time.time())}"
                    self.dashboard_data['clients'][attack_client_id] = {
                        'type': 'malicious',
                        'status': 'active',
                        'reputation': 0.5,
                        'last_anomaly_score': 0.8,
                        'updates_sent': 0,
                        'quarantined': False,
                        'location': {'city': 'Unknown', 'country': 'Unknown'},
                        'description': f'Simulated {attack_type} attacker',
                        'capabilities': ['Attack Simulation'],
                        'created_at': datetime.now().isoformat(),
                        'last_update': datetime.now().isoformat(),
                        'model_accuracy': 0.0,
                        'last_round': self.dashboard_data['current_round']
                    }
                    malicious_clients = [attack_client_id]
                
                # Simulate attack on random malicious client
                target_client = np.random.choice(malicious_clients)
                
                # Create high-severity security event
                self.create_security_event(target_client, attack_type, 0.9)
                
                # Broadcast update
                self.socketio.emit('dashboard_update', self.dashboard_data)
                self.broadcast_message(f"ðŸš¨ {attack_type.replace('_', ' ').title()} attack simulated!", "danger")
                
                return jsonify({
                    'message': 'Attack simulation started',
                    'attack_type': attack_type,
                    'target_client': target_client,
                    'intensity': intensity
                }), 200
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
    
    def setup_websockets(self):
        """Setup WebSocket event handlers."""
        
        @self.socketio.on('connect')
        def handle_connect():
            print(f"âœ… Client connected: {request.sid}")
            emit('connection_status', {'status': 'connected'})
            emit('dashboard_update', self.dashboard_data)
        
        @self.socketio.on('disconnect')
        def handle_disconnect():
            print(f"âŒ Client disconnected: {request.sid}")
        
        @self.socketio.on('request_update')
        def handle_request_update():
            emit('dashboard_update', self.dashboard_data)
    
    def start_monitoring(self):
        """Start system monitoring."""
        if not self.monitoring_active:
            self.monitoring_active = True
            self.dashboard_data['system_status'] = 'running'
            
            self.monitor_thread = threading.Thread(target=self.monitoring_loop)
            self.monitor_thread.daemon = True
            self.monitor_thread.start()
            
            self.broadcast_message("ðŸš€ System monitoring started", "success")
    
    def stop_monitoring(self):
        """Stop system monitoring."""
        self.monitoring_active = False
        self.dashboard_data['system_status'] = 'stopped'
        self.broadcast_message("ðŸ›‘ System monitoring stopped", "info")
    
    def reset_system(self):
        """Reset system state."""
        self.stop_monitoring()
        self.dashboard_data['current_round'] = 0
        
        # Reset metrics
        for key in ['timestamps', 'model_accuracy', 'security_events']:
            self.dashboard_data['metrics'][key] = []
        
        for client_id in self.dashboard_data['clients'].keys():
            self.dashboard_data['metrics']['anomaly_scores'][client_id] = []
            self.dashboard_data['metrics']['reputation_scores'][client_id] = []
        
        # Reset client states
        for client_info in self.dashboard_data['clients'].values():
            client_info.update({
                'reputation': 1.0,
                'last_anomaly_score': 0.0,
                'updates_sent': 0,
                'quarantined': False
            })
        
        self.broadcast_message("ðŸ”„ System reset completed", "info")
    
    def monitoring_loop(self):
        """Main monitoring loop."""
        while self.monitoring_active:
            try:
                self.dashboard_data['current_round'] += 1
                round_number = self.dashboard_data['current_round']
                
                timestamp = datetime.now().isoformat()
                self.dashboard_data['metrics']['timestamps'].append(timestamp)
                
                # Process each client
                for client_id, client_info in self.dashboard_data['clients'].items():
                    if client_info['quarantined']:
                        continue
                    
                    # Generate anomaly score based on client type
                    if client_info['type'] == 'malicious' and round_number > 10:
                        anomaly_score = np.random.uniform(0.7, 0.95)
                        if anomaly_score > 0.8:
                            self.create_security_event(client_id, 'high_anomaly', anomaly_score)
                    else:
                        anomaly_score = np.random.uniform(0.0, 0.4)
                    
                    client_info['last_anomaly_score'] = anomaly_score
                    client_info['updates_sent'] += 1
                    client_info['last_round'] = round_number
                    client_info['last_update'] = timestamp

                    # â”€â”€â”€ Generate SHAP explanation for anomalous clients â”€â”€â”€
                    SHAP_FEATURES = [
                        'weight_mean', 'weight_variance', 'weight_std',
                        'gradient_l2_norm', 'gradient_l1_norm',
                        'layer_norm_mean', 'layer_norm_std',
                        'sparsity_ratio', 'zero_weight_ratio',
                        'skewness', 'kurtosis', 'param_count_ratio',
                    ]
                    if anomaly_score > self.config['anomaly_threshold']:
                        # High-anomaly clients: features that drive the score up
                        shap_values = {}
                        for feat in SHAP_FEATURES:
                            if feat in ('gradient_l2_norm', 'weight_variance', 'skewness', 'kurtosis'):
                                shap_values[feat] = float(np.random.uniform(0.08, 0.25))
                            elif feat in ('weight_mean', 'layer_norm_mean'):
                                shap_values[feat] = float(np.random.uniform(-0.12, -0.03))
                            else:
                                shap_values[feat] = float(np.random.uniform(-0.06, 0.06))
                        client_info['shap_explanation'] = {
                            'features': shap_values,
                            'anomaly_score': anomaly_score,
                            'timestamp': timestamp,
                            'explanation': f"Client flagged: high gradient norm and weight variance indicate {client_info['type']} behavior.",
                        }
                    elif anomaly_score > 0.2:
                        # Moderate-anomaly clients: mild SHAP values
                        shap_values = {}
                        for feat in SHAP_FEATURES:
                            shap_values[feat] = float(np.random.uniform(-0.05, 0.07))
                        client_info['shap_explanation'] = {
                            'features': shap_values,
                            'anomaly_score': anomaly_score,
                            'timestamp': timestamp,
                            'explanation': "Minor statistical deviations detected. Monitoring for escalation.",
                        }
                    else:
                        # Clean clients: mostly negative SHAP (contributing to low score)
                        shap_values = {}
                        for feat in SHAP_FEATURES:
                            shap_values[feat] = float(np.random.uniform(-0.08, 0.02))
                        client_info['shap_explanation'] = {
                            'features': shap_values,
                            'anomaly_score': anomaly_score,
                            'timestamp': timestamp,
                            'explanation': "All model update statistics are within normal bounds.",
                        }

                    # Update reputation
                    if anomaly_score > self.config['anomaly_threshold']:
                        client_info['reputation'] *= 0.85
                        if client_info['reputation'] < 0.3:
                            client_info['quarantined'] = True
                            self.create_security_event(client_id, 'quarantine', anomaly_score)
                            self.broadcast_message(f"âš ï¸ Client {client_id} quarantined", "warning")
                    else:
                        client_info['reputation'] = min(1.0, client_info['reputation'] * 1.005)
                    
                    # Store metrics
                    if client_id not in self.dashboard_data['metrics']['anomaly_scores']:
                        self.dashboard_data['metrics']['anomaly_scores'][client_id] = []
                    if client_id not in self.dashboard_data['metrics']['reputation_scores']:
                        self.dashboard_data['metrics']['reputation_scores'][client_id] = []
                    
                    self.dashboard_data['metrics']['anomaly_scores'][client_id].append(anomaly_score)
                    self.dashboard_data['metrics']['reputation_scores'][client_id].append(client_info['reputation'])
                
                # Simulate model accuracy
                base_accuracy = 0.75 + (round_number * 0.003)
                noise = np.random.normal(0, 0.02)
                accuracy = min(0.98, max(0.6, base_accuracy + noise))
                self.dashboard_data['metrics']['model_accuracy'].append(accuracy)
                
                # Keep only last 100 data points
                self._trim_metrics(100)
                
                # Broadcast update
                self.socketio.emit('dashboard_update', self.dashboard_data)
                
                time.sleep(self.config['update_interval'])
                
            except Exception as e:
                print(f"âŒ Monitoring error: {e}")
                time.sleep(1)
    
    def create_security_event(self, client_id: str, event_type: str, anomaly_score: float):
        """Create a security event."""
        event = {
            'timestamp': datetime.now().isoformat(),
            'client_id': client_id,
            'event_type': event_type,
            'anomaly_score': anomaly_score,
            'severity': 'high' if anomaly_score > 0.8 else 'medium',
            'description': f"Security event: {event_type} for client {client_id}"
        }
        
        self.dashboard_data['metrics']['security_events'].append(event)
        
        if len(self.dashboard_data['metrics']['security_events']) > 50:
            self.dashboard_data['metrics']['security_events'] = self.dashboard_data['metrics']['security_events'][-50:]
    
    def broadcast_message(self, message: str, level: str = "info"):
        """Broadcast message to all connected clients."""
        self.socketio.emit('system_message', {
            'message': message,
            'level': level,
            'timestamp': datetime.now().isoformat()
        })
    
    def _trim_metrics(self, max_points: int):
        """Trim metrics to keep only the last N points."""
        for key in ['timestamps', 'model_accuracy']:
            if len(self.dashboard_data['metrics'][key]) > max_points:
                self.dashboard_data['metrics'][key] = self.dashboard_data['metrics'][key][-max_points:]
        
        for client_id in self.dashboard_data['clients'].keys():
            for score_type in ['anomaly_scores', 'reputation_scores']:
                if client_id in self.dashboard_data['metrics'][score_type]:
                    if len(self.dashboard_data['metrics'][score_type][client_id]) > max_points:
                        self.dashboard_data['metrics'][score_type][client_id] = \
                            self.dashboard_data['metrics'][score_type][client_id][-max_points:]
    
    def run(self, host='127.0.0.1', port=5000, debug=False):
        """Run the dashboard server."""
        print(f"ðŸš€ Starting QSFL-CAAD Dashboard")
        print(f"ðŸ“Š Dashboard URL: http://{host}:{port}")
        print(f"ðŸ›‘ Press Ctrl+C to stop")
        print(f"âœ¨ Features: Real-time monitoring, anomaly detection, client management")
        
        try:
            self.socketio.run(self.app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
        except KeyboardInterrupt:
            print("\nðŸ›‘ Dashboard stopped")

def main():
    """Main function."""
    dashboard = WorkingDashboard()
    dashboard.run(host='127.0.0.1', port=5000, debug=False)

if __name__ == "__main__":
    main()
