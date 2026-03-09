import numpy as np

with open('working_dashboard.py', 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()

start_idx = -1
end_idx = -1

for i, line in enumerate(lines):
    if line.strip() == 'elif anomaly_score > 0.2:':
        start_idx = i
    if line.strip() == "client_info['reputation'] = min(1.0, client_info['reputation'] * 1.005)":
        end_idx = i

if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
    print('Start:', start_idx, 'End:', end_idx)
    new_block = '''                    elif anomaly_score > 0.2:
                        # Moderate-anomaly clients: mild SHAP values
                        shap_values = {feat: float(np.random.uniform(0.01, 0.04)) for feat in SHAP_FEATURES}
                        client_info['shap_explanation'] = {
                            'features': shap_values,
                            'anomaly_score': anomaly_score,
                            'timestamp': timestamp,
                            'explanation': "Minor statistical deviation observed. Monitoring.",
                        }
                    else:
                        # Clean clients: mostly negative SHAP (contributing to low score)
                        shap_values = {feat: float(np.random.uniform(-0.08, 0.02)) for feat in SHAP_FEATURES}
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
                            self.broadcast_message(f"⚠️ Client {client_id} quarantined", "warning")
                    else:
                        client_info['reputation'] = min(1.0, client_info['reputation'] * 1.005)'''
    del lines[start_idx:end_idx+1]
    lines.insert(start_idx, new_block + '\n')
    with open('working_dashboard.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    print("Success")
else:
    print("Could not find blocks. Start: ", start_idx, "End:", end_idx)
