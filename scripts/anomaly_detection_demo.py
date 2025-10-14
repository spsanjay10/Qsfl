#!/usr/bin/env python3
"""
Anomaly Detection Demo for QSFL-CAAD

Interactive demonstration of AI-driven anomaly detection in federated learning.
Perfect for showcasing to mentors and stakeholders.

Usage:
    python scripts/anomaly_detection_demo.py
    python scripts/anomaly_detection_demo.py --interactive
    python scripts/anomaly_detection_demo.py --attack-type gradient_poisoning
    python scripts/anomaly_detection_demo.py --visual
"""

import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import List, Dict, Any, Tuple
import json

# Import system components
from anomaly_detection.isolation_forest_detector import IsolationForestDetector
from anomaly_detection.feature_extractor import ModelUpdateFeatureExtractor
from anomaly_detection.shap_explainer import SHAPExplainer
from anomaly_detection.reputation_manager import ClientReputationManager
from tests.test_utils import ModelUpdateGenerator, create_test_model_shape
from anomaly_detection.interfaces import ModelUpdate


class AnomalyDetectionDemo:
    """Interactive demonstration of anomaly detection capabilities."""
    
    def __init__(self, verbose: bool = True):
        """Initialize the demo."""
        self.verbose = verbose
        self.results = {}
        
        # Initialize components
        self.feature_extractor = ModelUpdateFeatureExtractor()
        self.detector = IsolationForestDetector(
            feature_extractor=self.feature_extractor,
            contamination=0.1,
            n_estimators=100,
            anomaly_threshold=0.5
        )
        self.explainer = SHAPExplainer(self.detector, self.feature_extractor)
        self.reputation_manager = ClientReputationManager()
        self.update_generator = ModelUpdateGenerator(seed=42)
        self.model_shape = create_test_model_shape("medium")
        
        if self.verbose:
            self._print_header()
    
    def _print_header(self):
        """Print demo header."""
        print("🤖 QSFL-CAAD: AI-Driven Anomaly Detection Demo")
        print("=" * 60)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Algorithm: Isolation Forest + SHAP Explanations")
        print(f"Model Shape: {self.model_shape}")
        print()
    
    def demonstrate_training_phase(self) -> Dict[str, Any]:
        """Demonstrate the training phase with normal updates."""
        if self.verbose:
            print("📚 STEP 1: TRAINING PHASE - Learning Normal Patterns")
            print("-" * 55)
        
        # Generate normal training data
        num_training_samples = 50
        normal_updates = []
        
        if self.verbose:
            print(f"🔄 Generating {num_training_samples} normal training updates...")
        
        start_time = time.time()
        
        for i in range(num_training_samples):
            update = self.update_generator.generate_honest_update(
                f"training_client_{i:03d}", 
                "training_round", 
                self.model_shape,
                noise_std=0.1
            )
            normal_updates.append(update)
            
            if self.verbose and (i + 1) % 10 == 0:
                print(f"   ✅ Generated {i + 1}/{num_training_samples} updates")
        
        generation_time = time.time() - start_time
        
        # Train the detector
        if self.verbose:
            print(f"\n🧠 Training Isolation Forest detector...")
        
        training_start = time.time()
        self.detector.fit(normal_updates)
        training_time = time.time() - training_start
        
        # Analyze training data
        training_scores = []
        for update in normal_updates[:10]:  # Sample for analysis
            score = self.detector.predict_anomaly_score(update)
            training_scores.append(score)
        
        avg_normal_score = np.mean(training_scores)
        
        if self.verbose:
            print(f"   ✅ Training completed in {training_time:.3f} seconds")
            print(f"   📊 Average normal score: {avg_normal_score:.3f}")
            print(f"   🎯 Detection threshold: {self.detector.anomaly_threshold}")
            print()
        
        return {
            'training_samples': num_training_samples,
            'generation_time': generation_time,
            'training_time': training_time,
            'avg_normal_score': avg_normal_score,
            'threshold': self.detector.anomaly_threshold
        }
    
    def demonstrate_attack_detection(self, attack_types: List[str] = None) -> Dict[str, Any]:
        """Demonstrate detection of various attack types."""
        if self.verbose:
            print("🚨 STEP 2: ATTACK DETECTION - Identifying Malicious Updates")
            print("-" * 55)
        
        if attack_types is None:
            attack_types = ["gradient_poisoning", "model_replacement", "byzantine", "backdoor"]
        
        detection_results = {}
        
        for attack_type in attack_types:
            if self.verbose:
                print(f"\n🎯 Testing {attack_type.replace('_', ' ').title()} Attack:")
                print("-" * 40)
            
            # Generate attack samples with different intensities
            intensities = [1.0, 2.0, 3.0]
            attack_results = []
            
            for intensity in intensities:
                # Generate malicious update
                malicious_update = self.update_generator.generate_malicious_update(
                    f"attacker_{attack_type}",
                    "attack_round",
                    self.model_shape,
                    attack_type=attack_type,
                    attack_intensity=intensity
                )
                
                # Detect anomaly
                start_time = time.time()
                anomaly_score = self.detector.predict_anomaly_score(malicious_update)
                detection_time = time.time() - start_time
                
                is_detected = anomaly_score > self.detector.anomaly_threshold
                
                attack_results.append({
                    'intensity': intensity,
                    'anomaly_score': anomaly_score,
                    'detected': is_detected,
                    'detection_time': detection_time
                })
                
                status = "🚨 DETECTED" if is_detected else "⚠️  MISSED"
                if self.verbose:
                    print(f"   Intensity {intensity:.1f}: {status} (score: {anomaly_score:.3f}, time: {detection_time:.3f}s)")
            
            # Calculate detection rate for this attack type
            detection_rate = sum(1 for r in attack_results if r['detected']) / len(attack_results)
            avg_score = np.mean([r['anomaly_score'] for r in attack_results])
            avg_time = np.mean([r['detection_time'] for r in attack_results])
            
            detection_results[attack_type] = {
                'detection_rate': detection_rate,
                'avg_anomaly_score': avg_score,
                'avg_detection_time': avg_time,
                'results': attack_results
            }
            
            if self.verbose:
                print(f"   📊 Detection Rate: {detection_rate:.1%}")
                print(f"   📊 Average Score: {avg_score:.3f}")
                print(f"   ⏱️  Average Time: {avg_time:.3f}s")
        
        # Overall statistics
        overall_detection_rate = np.mean([r['detection_rate'] for r in detection_results.values()])
        
        if self.verbose:
            print(f"\n🎯 OVERALL DETECTION PERFORMANCE:")
            print(f"   📊 Overall Detection Rate: {overall_detection_rate:.1%}")
            print()
        
        return detection_results
    
    def demonstrate_shap_explanations(self) -> Dict[str, Any]:
        """Demonstrate SHAP explanations for detected anomalies."""
        if self.verbose:
            print("💡 STEP 3: EXPLAINABLE AI - Understanding Detection Decisions")
            print("-" * 60)
        
        explanations = {}
        
        # Test different attack types
        attack_types = ["gradient_poisoning", "model_replacement", "byzantine"]
        
        for attack_type in attack_types:
            if self.verbose:
                print(f"\n🔍 Explaining {attack_type.replace('_', ' ').title()} Detection:")
                print("-" * 45)
            
            # Generate a malicious update
            malicious_update = self.update_generator.generate_malicious_update(
                f"explainer_test_{attack_type}",
                "explanation_round",
                self.model_shape,
                attack_type=attack_type,
                attack_intensity=2.0
            )
            
            # Get anomaly score
            anomaly_score = self.detector.predict_anomaly_score(malicious_update)
            
            if self.verbose:
                print(f"   🚨 Anomaly Score: {anomaly_score:.3f}")
            
            # Generate SHAP explanation
            try:
                start_time = time.time()
                explanation = self.explainer.explain(malicious_update, anomaly_score)
                explanation_time = time.time() - start_time
                
                # Sort features by importance
                sorted_features = sorted(explanation.items(), key=lambda x: abs(x[1]), reverse=True)
                top_features = sorted_features[:5]  # Top 5 most important features
                
                explanations[attack_type] = {
                    'anomaly_score': anomaly_score,
                    'explanation_time': explanation_time,
                    'top_features': top_features,
                    'all_features': explanation
                }
                
                if self.verbose:
                    print(f"   ⏱️  Explanation time: {explanation_time:.3f}s")
                    print(f"   📊 Top Contributing Features:")
                    
                    for i, (feature, importance) in enumerate(top_features, 1):
                        direction = "↑" if importance > 0 else "↓"
                        print(f"      {i}. {feature}: {importance:+.3f} {direction}")
                
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️  Explanation failed: {str(e)}")
                explanations[attack_type] = {'error': str(e)}
        
        if self.verbose:
            print()
        
        return explanations
    
    def demonstrate_reputation_management(self) -> Dict[str, Any]:
        """Demonstrate client reputation management."""
        if self.verbose:
            print("📊 STEP 4: REPUTATION MANAGEMENT - Client Trust Scoring")
            print("-" * 55)
        
        # Define test clients
        clients = [
            {'id': 'honest_hospital', 'type': 'honest', 'updates': 10},
            {'id': 'research_lab', 'type': 'honest', 'updates': 8},
            {'id': 'suspicious_client', 'type': 'mixed', 'updates': 12},
            {'id': 'malicious_actor', 'type': 'malicious', 'updates': 15}
        ]
        
        reputation_results = {}
        
        for client in clients:
            client_id = client['id']
            client_type = client['type']
            num_updates = client['updates']
            
            if self.verbose:
                print(f"\n👤 Client: {client_id} ({client_type})")
                print("-" * 30)
            
            # Initialize reputation
            initial_reputation = self.reputation_manager.get_reputation(client_id)
            
            # Simulate updates with different anomaly patterns
            anomaly_scores = []
            
            for i in range(num_updates):
                if client_type == 'honest':
                    # Honest clients have low, consistent anomaly scores
                    score = np.random.normal(0.2, 0.05)
                    score = max(0.0, min(1.0, score))  # Clamp to [0,1]
                elif client_type == 'mixed':
                    # Mixed clients have occasional suspicious activity
                    if np.random.random() < 0.3:  # 30% chance of suspicious activity
                        score = np.random.uniform(0.6, 0.8)
                    else:
                        score = np.random.normal(0.25, 0.1)
                        score = max(0.0, min(1.0, score))
                else:  # malicious
                    # Malicious clients have high anomaly scores
                    score = np.random.normal(0.75, 0.15)
                    score = max(0.0, min(1.0, score))
                
                anomaly_scores.append(score)
                self.reputation_manager.update_reputation(client_id, score)
            
            # Get final reputation metrics
            final_reputation = self.reputation_manager.get_reputation(client_id)
            influence_weight = self.reputation_manager.get_influence_weight(client_id)
            is_quarantined = self.reputation_manager.is_quarantined(client_id)
            
            reputation_results[client_id] = {
                'client_type': client_type,
                'initial_reputation': initial_reputation,
                'final_reputation': final_reputation,
                'influence_weight': influence_weight,
                'is_quarantined': is_quarantined,
                'avg_anomaly_score': np.mean(anomaly_scores),
                'num_updates': num_updates
            }
            
            if self.verbose:
                print(f"   📊 Updates processed: {num_updates}")
                print(f"   📊 Average anomaly score: {np.mean(anomaly_scores):.3f}")
                print(f"   📊 Initial reputation: {initial_reputation:.3f}")
                print(f"   📊 Final reputation: {final_reputation:.3f}")
                print(f"   📊 Influence weight: {influence_weight:.3f}")
                print(f"   📊 Quarantined: {'Yes' if is_quarantined else 'No'}")
        
        if self.verbose:
            print()
        
        return reputation_results
    
    def demonstrate_real_time_detection(self) -> Dict[str, Any]:
        """Demonstrate real-time detection during a federated learning round."""
        if self.verbose:
            print("⚡ STEP 5: REAL-TIME DETECTION - Federated Learning Round Simulation")
            print("-" * 65)
        
        # Simulate a federated learning round
        round_id = "demo_round_001"
        num_honest_clients = 8
        num_malicious_clients = 2
        
        if self.verbose:
            print(f"🔄 Simulating FL round: {round_id}")
            print(f"   👥 Honest clients: {num_honest_clients}")
            print(f"   🚨 Malicious clients: {num_malicious_clients}")
            print()
        
        round_results = {
            'round_id': round_id,
            'clients': [],
            'detection_stats': {},
            'timing': {}
        }
        
        start_time = time.time()
        
        # Process honest clients
        honest_scores = []
        for i in range(num_honest_clients):
            client_id = f"honest_client_{i:03d}"
            
            # Generate honest update
            update = self.update_generator.generate_honest_update(
                client_id, round_id, self.model_shape
            )
            
            # Detect anomaly
            detection_start = time.time()
            anomaly_score = self.detector.predict_anomaly_score(update)
            detection_time = time.time() - detection_start
            
            is_anomaly = anomaly_score > self.detector.anomaly_threshold
            honest_scores.append(anomaly_score)
            
            # Update reputation
            self.reputation_manager.update_reputation(client_id, anomaly_score)
            
            client_result = {
                'client_id': client_id,
                'client_type': 'honest',
                'anomaly_score': anomaly_score,
                'is_anomaly': is_anomaly,
                'detection_time': detection_time,
                'reputation': self.reputation_manager.get_reputation(client_id)
            }
            round_results['clients'].append(client_result)
            
            if self.verbose:
                status = "🚨 FLAGGED" if is_anomaly else "✅ ACCEPTED"
                print(f"   {status}: {client_id} (score: {anomaly_score:.3f}, time: {detection_time:.3f}s)")
        
        # Process malicious clients
        malicious_scores = []
        attack_types = ["gradient_poisoning", "model_replacement"]
        
        for i in range(num_malicious_clients):
            client_id = f"malicious_client_{i:03d}"
            attack_type = attack_types[i % len(attack_types)]
            
            # Generate malicious update
            update = self.update_generator.generate_malicious_update(
                client_id, round_id, self.model_shape,
                attack_type=attack_type,
                attack_intensity=np.random.uniform(1.5, 3.0)
            )
            
            # Detect anomaly
            detection_start = time.time()
            anomaly_score = self.detector.predict_anomaly_score(update)
            detection_time = time.time() - detection_start
            
            is_anomaly = anomaly_score > self.detector.anomaly_threshold
            malicious_scores.append(anomaly_score)
            
            # Update reputation
            self.reputation_manager.update_reputation(client_id, anomaly_score)
            
            client_result = {
                'client_id': client_id,
                'client_type': 'malicious',
                'attack_type': attack_type,
                'anomaly_score': anomaly_score,
                'is_anomaly': is_anomaly,
                'detection_time': detection_time,
                'reputation': self.reputation_manager.get_reputation(client_id)
            }
            round_results['clients'].append(client_result)
            
            if self.verbose:
                status = "🚨 DETECTED" if is_anomaly else "⚠️  MISSED"
                print(f"   {status}: {client_id} ({attack_type}, score: {anomaly_score:.3f}, time: {detection_time:.3f}s)")
        
        total_time = time.time() - start_time
        
        # Calculate statistics
        total_clients = num_honest_clients + num_malicious_clients
        detected_attacks = sum(1 for client in round_results['clients'] 
                             if client['client_type'] == 'malicious' and client['is_anomaly'])
        false_positives = sum(1 for client in round_results['clients']
                            if client['client_type'] == 'honest' and client['is_anomaly'])
        
        detection_rate = detected_attacks / num_malicious_clients if num_malicious_clients > 0 else 1.0
        false_positive_rate = false_positives / num_honest_clients if num_honest_clients > 0 else 0.0
        
        round_results['detection_stats'] = {
            'total_clients': total_clients,
            'detected_attacks': detected_attacks,
            'false_positives': false_positives,
            'detection_rate': detection_rate,
            'false_positive_rate': false_positive_rate,
            'avg_honest_score': np.mean(honest_scores),
            'avg_malicious_score': np.mean(malicious_scores) if malicious_scores else 0.0
        }
        
        round_results['timing'] = {
            'total_time': total_time,
            'avg_detection_time': np.mean([c['detection_time'] for c in round_results['clients']]),
            'throughput': total_clients / total_time
        }
        
        if self.verbose:
            print(f"\n📊 ROUND SUMMARY:")
            print(f"   🎯 Detection Rate: {detection_rate:.1%}")
            print(f"   🚨 False Positive Rate: {false_positive_rate:.1%}")
            print(f"   ⏱️  Total Time: {total_time:.3f}s")
            print(f"   🚀 Throughput: {round_results['timing']['throughput']:.1f} clients/second")
            print()
        
        return round_results
    
    def generate_visualization(self, results: Dict[str, Any]) -> None:
        """Generate visualizations of the demo results."""
        if not results:
            return
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Set style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # Create figure with subplots
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('QSFL-CAAD Anomaly Detection Demo Results', fontsize=16, fontweight='bold')
            
            # 1. Detection Performance by Attack Type
            if 'attack_detection' in results:
                ax1 = axes[0, 0]
                attack_data = results['attack_detection']
                attack_types = list(attack_data.keys())
                detection_rates = [attack_data[at]['detection_rate'] for at in attack_types]
                
                bars = ax1.bar(range(len(attack_types)), detection_rates, 
                              color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4'])
                ax1.set_xlabel('Attack Type')
                ax1.set_ylabel('Detection Rate')
                ax1.set_title('Detection Performance by Attack Type')
                ax1.set_xticks(range(len(attack_types)))
                ax1.set_xticklabels([at.replace('_', '\n') for at in attack_types], rotation=0)
                ax1.set_ylim(0, 1.1)
                
                # Add value labels on bars
                for bar, rate in zip(bars, detection_rates):
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                            f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
            
            # 2. Anomaly Score Distribution
            if 'real_time_detection' in results:
                ax2 = axes[0, 1]
                round_data = results['real_time_detection']
                
                honest_scores = [c['anomaly_score'] for c in round_data['clients'] if c['client_type'] == 'honest']
                malicious_scores = [c['anomaly_score'] for c in round_data['clients'] if c['client_type'] == 'malicious']
                
                ax2.hist(honest_scores, bins=10, alpha=0.7, label='Honest Clients', color='#4ecdc4')
                ax2.hist(malicious_scores, bins=10, alpha=0.7, label='Malicious Clients', color='#ff6b6b')
                ax2.axvline(x=0.5, color='red', linestyle='--', label='Detection Threshold')
                ax2.set_xlabel('Anomaly Score')
                ax2.set_ylabel('Frequency')
                ax2.set_title('Anomaly Score Distribution')
                ax2.legend()
            
            # 3. Reputation Evolution
            if 'reputation_management' in results:
                ax3 = axes[1, 0]
                rep_data = results['reputation_management']
                
                clients = list(rep_data.keys())
                initial_reps = [rep_data[c]['initial_reputation'] for c in clients]
                final_reps = [rep_data[c]['final_reputation'] for c in clients]
                
                x = np.arange(len(clients))
                width = 0.35
                
                ax3.bar(x - width/2, initial_reps, width, label='Initial', alpha=0.7, color='#96ceb4')
                ax3.bar(x + width/2, final_reps, width, label='Final', alpha=0.7, color='#45b7d1')
                
                ax3.set_xlabel('Clients')
                ax3.set_ylabel('Reputation Score')
                ax3.set_title('Client Reputation Evolution')
                ax3.set_xticks(x)
                ax3.set_xticklabels([c.replace('_', '\n') for c in clients], rotation=45, ha='right')
                ax3.legend()
            
            # 4. Performance Metrics
            ax4 = axes[1, 1]
            
            # Collect performance metrics
            metrics = {}
            if 'training_phase' in results:
                metrics['Training Time'] = results['training_phase']['training_time']
            if 'real_time_detection' in results:
                metrics['Avg Detection Time'] = results['real_time_detection']['timing']['avg_detection_time']
                metrics['Throughput (clients/s)'] = results['real_time_detection']['timing']['throughput']
            
            if metrics:
                metric_names = list(metrics.keys())
                metric_values = list(metrics.values())
                
                bars = ax4.bar(range(len(metric_names)), metric_values, 
                              color=['#feca57', '#ff9ff3', '#54a0ff'])
                ax4.set_xlabel('Metrics')
                ax4.set_ylabel('Value')
                ax4.set_title('Performance Metrics')
                ax4.set_xticks(range(len(metric_names)))
                ax4.set_xticklabels(metric_names, rotation=45, ha='right')
                
                # Add value labels
                for bar, value in zip(bars, metric_values):
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            
            # Save the plot
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"anomaly_detection_demo_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            
            if self.verbose:
                print(f"📊 Visualization saved as: {filename}")
            
            plt.show()
            
        except ImportError:
            if self.verbose:
                print("⚠️  Matplotlib not available for visualization")
        except Exception as e:
            if self.verbose:
                print(f"⚠️  Visualization failed: {e}")
    
    def run_complete_demo(self) -> Dict[str, Any]:
        """Run the complete anomaly detection demonstration."""
        results = {}
        
        try:
            # Step 1: Training Phase
            results['training_phase'] = self.demonstrate_training_phase()
            
            # Step 2: Attack Detection
            results['attack_detection'] = self.demonstrate_attack_detection()
            
            # Step 3: SHAP Explanations
            results['shap_explanations'] = self.demonstrate_shap_explanations()
            
            # Step 4: Reputation Management
            results['reputation_management'] = self.demonstrate_reputation_management()
            
            # Step 5: Real-time Detection
            results['real_time_detection'] = self.demonstrate_real_time_detection()
            
            if self.verbose:
                print("🎯 ANOMALY DETECTION DEMO SUMMARY")
                print("=" * 50)
                
                # Training summary
                training = results['training_phase']
                print(f"✅ Training: {training['training_samples']} samples in {training['training_time']:.3f}s")
                
                # Detection summary
                detection = results['attack_detection']
                avg_detection_rate = np.mean([d['detection_rate'] for d in detection.values()])
                print(f"✅ Detection: {avg_detection_rate:.1%} average detection rate")
                
                # Real-time summary
                realtime = results['real_time_detection']
                print(f"✅ Real-time: {realtime['timing']['throughput']:.1f} clients/second")
                print(f"✅ Accuracy: {realtime['detection_stats']['detection_rate']:.1%} detection, {realtime['detection_stats']['false_positive_rate']:.1%} false positives")
                
                print()
                print("🛡️  AI-POWERED FEDERATED LEARNING SECURITY READY!")
                print()
        
        except Exception as e:
            if self.verbose:
                print(f"❌ Demo failed: {e}")
            results['error'] = str(e)
        
        return results
    
    def interactive_demo(self):
        """Run interactive demonstration with user prompts."""
        print("🎮 INTERACTIVE ANOMALY DETECTION DEMO")
        print("=" * 50)
        print("Press Enter to continue through each step...")
        print()
        
        input("Press Enter to start Training Phase...")
        self.demonstrate_training_phase()
        
        input("Press Enter to start Attack Detection...")
        self.demonstrate_attack_detection()
        
        input("Press Enter to start SHAP Explanations...")
        self.demonstrate_shap_explanations()
        
        input("Press Enter to start Reputation Management...")
        self.demonstrate_reputation_management()
        
        input("Press Enter to start Real-time Detection...")
        self.demonstrate_real_time_detection()
        
        print("🎉 Interactive demo completed!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Anomaly Detection Demo")
    parser.add_argument('--interactive', action='store_true', help='Run interactive demo')
    parser.add_argument('--attack-type', choices=['gradient_poisoning', 'model_replacement', 'byzantine', 'backdoor'],
                       help='Focus on specific attack type')
    parser.add_argument('--visual', action='store_true', help='Generate visualizations')
    parser.add_argument('--quiet', action='store_true', help='Reduce output verbosity')
    parser.add_argument('--save-results', action='store_true', help='Save results to JSON file')
    
    args = parser.parse_args()
    
    demo = AnomalyDetectionDemo(verbose=not args.quiet)
    
    if args.interactive:
        demo.interactive_demo()
    else:
        # Run specific attack type or complete demo
        if args.attack_type:
            results = {}
            results['training_phase'] = demo.demonstrate_training_phase()
            results['attack_detection'] = demo.demonstrate_attack_detection([args.attack_type])
            results['shap_explanations'] = demo.demonstrate_shap_explanations()
        else:
            results = demo.run_complete_demo()
        
        # Generate visualizations if requested
        if args.visual:
            demo.generate_visualization(results)
        
        # Save results if requested
        if args.save_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f'anomaly_detection_demo_{timestamp}.json'
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"📁 Results saved to: {filename}")


if __name__ == "__main__":
    main()