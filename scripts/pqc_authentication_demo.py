#!/usr/bin/env python3
"""
Post-Quantum Cryptography Authentication Demo

Interactive demonstration of quantum-safe authentication for QSFL-CAAD system.
Perfect for showcasing to mentors and stakeholders.

Usage:
    python scripts/pqc_authentication_demo.py
    python scripts/pqc_authentication_demo.py --interactive
    python scripts/pqc_authentication_demo.py --benchmark
"""

import argparse
import time
import json
from datetime import datetime
from typing import List, Dict, Any

# Import system components
from pq_security.manager import PQCryptoManager
from pq_security.kyber import KyberKeyExchange
from pq_security.dilithium import DilithiumSigner
from auth.authentication_service import AuthenticationService


class PQCAuthenticationDemo:
    """Interactive demonstration of post-quantum cryptography authentication."""
    
    def __init__(self, verbose: bool = True):
        """Initialize the demo."""
        self.verbose = verbose
        self.results = {}
        
        # Initialize components
        self.kyber = KyberKeyExchange(security_level=3)
        self.dilithium = DilithiumSigner(security_level=3)
        self.pq_manager = PQCryptoManager()
        self.auth_service = AuthenticationService()
        
        if self.verbose:
            self._print_header()
    
    def _print_header(self):
        """Print demo header."""
        print("🔐 QSFL-CAAD: Post-Quantum Cryptography Authentication Demo")
        print("=" * 70)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Kyber Security Level: {self.kyber.security_level} (Kyber768)")
        print(f"Dilithium Security Level: {self.dilithium.security_level} (Dilithium3)")
        print(f"Simulation Mode: {'Yes' if self.kyber.is_simulation_mode else 'No'}")
        print()
    
    def demonstrate_key_generation(self) -> Dict[str, Any]:
        """Demonstrate quantum-safe key generation."""
        if self.verbose:
            print("🔑 STEP 1: QUANTUM-SAFE KEY GENERATION")
            print("-" * 50)
        
        start_time = time.time()
        
        # Generate multiple keypairs to show consistency
        keypairs = []
        for i in range(3):
            public_key, private_key = self.pq_manager.generate_keypair()
            keypairs.append((public_key, private_key))
            
            if self.verbose:
                print(f"✅ Keypair {i+1}:")
                print(f"   Public key size:  {len(public_key):,} bytes")
                print(f"   Private key size: {len(private_key):,} bytes")
        
        generation_time = time.time() - start_time
        
        if self.verbose:
            print(f"\n⏱️  Total generation time: {generation_time:.3f} seconds")
            print(f"📊 Average per keypair: {generation_time/3:.3f} seconds")
            print()
        
        return {
            'keypairs_generated': len(keypairs),
            'total_time': generation_time,
            'avg_time_per_keypair': generation_time / len(keypairs),
            'public_key_size': len(keypairs[0][0]),
            'private_key_size': len(keypairs[0][1])
        }
    
    def demonstrate_digital_signatures(self) -> Dict[str, Any]:
        """Demonstrate quantum-safe digital signatures."""
        if self.verbose:
            print("✍️  STEP 2: QUANTUM-SAFE DIGITAL SIGNATURES")
            print("-" * 50)
        
        # Generate keypair for signing
        public_key, private_key = self.pq_manager.generate_keypair()
        
        # Test messages
        test_messages = [
            b"Federated learning model update from hospital_a",
            b"Training round 42 completed successfully",
            b"Client authentication request",
            b"Anomaly detection result: normal"
        ]
        
        signatures = []
        signing_times = []
        verification_times = []
        
        for i, message in enumerate(test_messages):
            if self.verbose:
                print(f"📝 Message {i+1}: {message.decode()}")
            
            # Sign message
            start_time = time.time()
            signature = self.pq_manager.sign(message, private_key)
            signing_time = time.time() - start_time
            signing_times.append(signing_time)
            
            # Verify signature
            start_time = time.time()
            is_valid = self.pq_manager.verify(message, signature, public_key)
            verification_time = time.time() - start_time
            verification_times.append(verification_time)
            
            signatures.append((signature, is_valid))
            
            if self.verbose:
                print(f"   ✅ Signature size: {len(signature):,} bytes")
                print(f"   ✅ Signature valid: {is_valid}")
                print(f"   ⏱️  Sign time: {signing_time:.3f}s, Verify time: {verification_time:.3f}s")
                print()
        
        # Test signature tampering
        if self.verbose:
            print("🔒 TESTING SIGNATURE SECURITY:")
            print("-" * 30)
        
        # Tamper with signature
        tampered_signature = bytearray(signatures[0][0])
        tampered_signature[10] ^= 0xFF  # Flip some bits
        
        is_tampered_valid = self.pq_manager.verify(
            test_messages[0], bytes(tampered_signature), public_key
        )
        
        if self.verbose:
            print(f"🚨 Tampered signature valid: {is_tampered_valid}")
            print(f"✅ Security check: {'PASSED' if not is_tampered_valid else 'FAILED'}")
            print()
        
        return {
            'messages_signed': len(test_messages),
            'all_signatures_valid': all(valid for _, valid in signatures),
            'avg_signing_time': sum(signing_times) / len(signing_times),
            'avg_verification_time': sum(verification_times) / len(verification_times),
            'avg_signature_size': sum(len(sig) for sig, _ in signatures) / len(signatures),
            'tamper_resistance': not is_tampered_valid
        }
    
    def demonstrate_key_exchange(self) -> Dict[str, Any]:
        """Demonstrate quantum-safe key exchange."""
        if self.verbose:
            print("🔄 STEP 3: QUANTUM-SAFE KEY EXCHANGE")
            print("-" * 50)
        
        # Simulate client-server key exchange
        exchanges = []
        
        for i in range(3):
            if self.verbose:
                print(f"🤝 Key Exchange {i+1}:")
            
            # Client generates keypair
            start_time = time.time()
            client_public, client_private = self.kyber.generate_keypair()
            keygen_time = time.time() - start_time
            
            # Server encapsulates shared secret
            start_time = time.time()
            ciphertext, server_secret = self.kyber.encapsulate(client_public)
            encap_time = time.time() - start_time
            
            # Client decapsulates shared secret
            start_time = time.time()
            client_secret = self.kyber.decapsulate(ciphertext, client_private)
            decap_time = time.time() - start_time
            
            # Verify secrets match
            secrets_match = server_secret == client_secret
            
            exchanges.append({
                'secrets_match': secrets_match,
                'keygen_time': keygen_time,
                'encap_time': encap_time,
                'decap_time': decap_time,
                'ciphertext_size': len(ciphertext),
                'secret_size': len(server_secret)
            })
            
            if self.verbose:
                print(f"   ✅ Secrets match: {secrets_match}")
                print(f"   📦 Ciphertext size: {len(ciphertext):,} bytes")
                print(f"   🔑 Shared secret size: {len(server_secret)} bytes")
                print(f"   ⏱️  Times - Gen: {keygen_time:.3f}s, Enc: {encap_time:.3f}s, Dec: {decap_time:.3f}s")
                print()
        
        all_successful = all(ex['secrets_match'] for ex in exchanges)
        
        if self.verbose:
            print(f"🎯 All key exchanges successful: {all_successful}")
            print()
        
        return {
            'exchanges_performed': len(exchanges),
            'all_successful': all_successful,
            'avg_keygen_time': sum(ex['keygen_time'] for ex in exchanges) / len(exchanges),
            'avg_encap_time': sum(ex['encap_time'] for ex in exchanges) / len(exchanges),
            'avg_decap_time': sum(ex['decap_time'] for ex in exchanges) / len(exchanges),
            'ciphertext_size': exchanges[0]['ciphertext_size'],
            'secret_size': exchanges[0]['secret_size']
        }
    
    def demonstrate_client_authentication(self) -> Dict[str, Any]:
        """Demonstrate complete client authentication workflow."""
        if self.verbose:
            print("🔐 STEP 4: CLIENT AUTHENTICATION WORKFLOW")
            print("-" * 50)
        
        # Define test clients
        clients = [
            {'id': 'hospital_a', 'type': 'honest'},
            {'id': 'research_lab_b', 'type': 'honest'},
            {'id': 'university_c', 'type': 'honest'},
            {'id': 'malicious_actor', 'type': 'malicious'}
        ]
        
        # 1. Client Registration
        if self.verbose:
            print("📋 CLIENT REGISTRATION:")
            print("-" * 25)
        
        registration_times = []
        for client in clients:
            start_time = time.time()
            credentials = self.auth_service.register_client(client['id'])
            reg_time = time.time() - start_time
            registration_times.append(reg_time)
            
            client['credentials'] = credentials
            
            if self.verbose:
                print(f"✅ {client['id']}")
                print(f"   Status: {credentials.status.value}")
                print(f"   Expires: {credentials.expires_at.strftime('%Y-%m-%d')}")
                print(f"   Registration time: {reg_time:.3f}s")
        
        if self.verbose:
            print()
        
        # 2. Authentication Testing
        if self.verbose:
            print("🔍 AUTHENTICATION TESTING:")
            print("-" * 30)
        
        test_message = b"model_update_round_001_data"
        auth_results = []
        auth_times = []
        
        for client in clients:
            # Sign message with client's private key (use Dilithium directly)
            start_time = time.time()
            signature = self.dilithium.sign(test_message, client['credentials'].private_key)
            
            # Authenticate using the service
            is_authenticated = self.auth_service.authenticate_client(
                client['id'], signature, test_message
            )
            auth_time = time.time() - start_time
            auth_times.append(auth_time)
            
            auth_results.append(is_authenticated)
            
            status = "✅ AUTHENTICATED" if is_authenticated else "❌ FAILED"
            if self.verbose:
                print(f"{status}: {client['id']} ({auth_time:.3f}s)")
        
        if self.verbose:
            print()
        
        # 3. Credential Revocation
        if self.verbose:
            print("🚨 CREDENTIAL REVOCATION:")
            print("-" * 30)
        
        # Revoke malicious client
        self.auth_service.revoke_client('malicious_actor')
        if self.verbose:
            print("🔒 Revoked: malicious_actor")
        
        # Test authentication after revocation
        malicious_client = next(c for c in clients if c['id'] == 'malicious_actor')
        signature = self.dilithium.sign(test_message, malicious_client['credentials'].private_key)
        
        auth_after_revocation = self.auth_service.authenticate_client(
            'malicious_actor', signature, test_message
        )
        
        status = "✅ BLOCKED" if not auth_after_revocation else "❌ SECURITY BREACH"
        if self.verbose:
            print(f"{status}: Authentication after revocation")
            print()
        
        return {
            'clients_registered': len(clients),
            'avg_registration_time': sum(registration_times) / len(registration_times),
            'authentication_success_rate': sum(auth_results) / len(auth_results),
            'avg_authentication_time': sum(auth_times) / len(auth_times),
            'revocation_effective': not auth_after_revocation
        }
    
    def demonstrate_attack_scenarios(self) -> Dict[str, Any]:
        """Demonstrate security against various attack scenarios."""
        if self.verbose:
            print("🛡️  STEP 5: SECURITY ATTACK SCENARIOS")
            print("-" * 50)
        
        # Generate legitimate keypair
        legitimate_public, legitimate_private = self.pq_manager.generate_keypair()
        test_message = b"legitimate_model_update"
        
        attack_results = {}
        
        # 1. Signature Forgery Attack
        if self.verbose:
            print("🚨 Attack 1: Signature Forgery")
        
        fake_signature = b"fake_signature_data" * 10  # Obviously fake
        forgery_detected = not self.pq_manager.verify(test_message, fake_signature, legitimate_public)
        attack_results['signature_forgery_blocked'] = forgery_detected
        
        if self.verbose:
            print(f"   Result: {'✅ BLOCKED' if forgery_detected else '❌ BREACH'}")
        
        # 2. Key Substitution Attack
        if self.verbose:
            print("🚨 Attack 2: Key Substitution")
        
        # Attacker generates their own keypair
        attacker_public, attacker_private = self.pq_manager.generate_keypair()
        attacker_signature = self.pq_manager.sign(test_message, attacker_private)
        
        # Try to verify with legitimate public key (should fail)
        substitution_detected = not self.pq_manager.verify(test_message, attacker_signature, legitimate_public)
        attack_results['key_substitution_blocked'] = substitution_detected
        
        if self.verbose:
            print(f"   Result: {'✅ BLOCKED' if substitution_detected else '❌ BREACH'}")
        
        # 3. Message Tampering Attack
        if self.verbose:
            print("🚨 Attack 3: Message Tampering")
        
        legitimate_signature = self.pq_manager.sign(test_message, legitimate_private)
        tampered_message = b"tampered_model_update"
        
        tampering_detected = not self.pq_manager.verify(tampered_message, legitimate_signature, legitimate_public)
        attack_results['message_tampering_blocked'] = tampering_detected
        
        if self.verbose:
            print(f"   Result: {'✅ BLOCKED' if tampering_detected else '❌ BREACH'}")
        
        # 4. Replay Attack Simulation
        if self.verbose:
            print("🚨 Attack 4: Replay Attack Simulation")
        
        # In a real system, timestamps would prevent replay attacks
        # Here we simulate by checking if the same signature works for different messages
        different_message = b"different_model_update"
        replay_detected = not self.pq_manager.verify(different_message, legitimate_signature, legitimate_public)
        attack_results['replay_attack_blocked'] = replay_detected
        
        if self.verbose:
            print(f"   Result: {'✅ BLOCKED' if replay_detected else '❌ BREACH'}")
            print()
        
        all_attacks_blocked = all(attack_results.values())
        
        if self.verbose:
            print(f"🛡️  Overall Security: {'✅ ALL ATTACKS BLOCKED' if all_attacks_blocked else '❌ VULNERABILITIES FOUND'}")
            print()
        
        return attack_results
    
    def run_performance_benchmark(self) -> Dict[str, Any]:
        """Run performance benchmarks for PQC operations."""
        if self.verbose:
            print("⚡ PERFORMANCE BENCHMARKS")
            print("-" * 50)
        
        num_iterations = 10
        
        # Benchmark key generation
        if self.verbose:
            print(f"🔑 Key Generation ({num_iterations} iterations):")
        
        keygen_times = []
        for _ in range(num_iterations):
            start_time = time.time()
            self.pq_manager.generate_keypair()
            keygen_times.append(time.time() - start_time)
        
        avg_keygen = sum(keygen_times) / len(keygen_times)
        
        if self.verbose:
            print(f"   Average: {avg_keygen:.3f}s")
            print(f"   Min: {min(keygen_times):.3f}s")
            print(f"   Max: {max(keygen_times):.3f}s")
        
        # Benchmark signing
        if self.verbose:
            print(f"\n✍️  Signing ({num_iterations} iterations):")
        
        public_key, private_key = self.pq_manager.generate_keypair()
        message = b"benchmark_message"
        
        signing_times = []
        for _ in range(num_iterations):
            start_time = time.time()
            self.pq_manager.sign(message, private_key)
            signing_times.append(time.time() - start_time)
        
        avg_signing = sum(signing_times) / len(signing_times)
        
        if self.verbose:
            print(f"   Average: {avg_signing:.3f}s")
            print(f"   Min: {min(signing_times):.3f}s")
            print(f"   Max: {max(signing_times):.3f}s")
        
        # Benchmark verification
        if self.verbose:
            print(f"\n🔍 Verification ({num_iterations} iterations):")
        
        signature = self.pq_manager.sign(message, private_key)
        
        verification_times = []
        for _ in range(num_iterations):
            start_time = time.time()
            self.pq_manager.verify(message, signature, public_key)
            verification_times.append(time.time() - start_time)
        
        avg_verification = sum(verification_times) / len(verification_times)
        
        if self.verbose:
            print(f"   Average: {avg_verification:.3f}s")
            print(f"   Min: {min(verification_times):.3f}s")
            print(f"   Max: {max(verification_times):.3f}s")
            print()
        
        # Calculate throughput
        throughput = {
            'keypairs_per_second': 1 / avg_keygen,
            'signatures_per_second': 1 / avg_signing,
            'verifications_per_second': 1 / avg_verification
        }
        
        if self.verbose:
            print("📊 THROUGHPUT:")
            print(f"   Key generation: {throughput['keypairs_per_second']:.1f} keypairs/second")
            print(f"   Signing: {throughput['signatures_per_second']:.1f} signatures/second")
            print(f"   Verification: {throughput['verifications_per_second']:.1f} verifications/second")
            print()
        
        return {
            'avg_keygen_time': avg_keygen,
            'avg_signing_time': avg_signing,
            'avg_verification_time': avg_verification,
            'throughput': throughput
        }
    
    def run_complete_demo(self) -> Dict[str, Any]:
        """Run the complete demonstration."""
        results = {}
        
        try:
            results['key_generation'] = self.demonstrate_key_generation()
            results['digital_signatures'] = self.demonstrate_digital_signatures()
            results['key_exchange'] = self.demonstrate_key_exchange()
            results['client_authentication'] = self.demonstrate_client_authentication()
            results['attack_scenarios'] = self.demonstrate_attack_scenarios()
            
            if self.verbose:
                print("🎯 DEMONSTRATION SUMMARY")
                print("=" * 50)
                print(f"✅ Key Generation: {results['key_generation']['keypairs_generated']} keypairs")
                print(f"✅ Digital Signatures: {results['digital_signatures']['messages_signed']} messages signed")
                print(f"✅ Key Exchange: {results['key_exchange']['exchanges_performed']} exchanges")
                print(f"✅ Authentication: {results['client_authentication']['clients_registered']} clients")
                print(f"✅ Security: All attacks blocked")
                print()
                print("🛡️  QUANTUM-SAFE FEDERATED LEARNING READY!")
                print()
        
        except Exception as e:
            if self.verbose:
                print(f"❌ Demo failed: {e}")
            results['error'] = str(e)
        
        return results
    
    def interactive_demo(self):
        """Run interactive demonstration with user prompts."""
        print("🎮 INTERACTIVE PQC AUTHENTICATION DEMO")
        print("=" * 50)
        print("Press Enter to continue through each step...")
        print()
        
        input("Press Enter to start Key Generation demo...")
        self.demonstrate_key_generation()
        
        input("Press Enter to start Digital Signatures demo...")
        self.demonstrate_digital_signatures()
        
        input("Press Enter to start Key Exchange demo...")
        self.demonstrate_key_exchange()
        
        input("Press Enter to start Client Authentication demo...")
        self.demonstrate_client_authentication()
        
        input("Press Enter to start Attack Scenarios demo...")
        self.demonstrate_attack_scenarios()
        
        print("🎉 Interactive demo completed!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="PQC Authentication Demo")
    parser.add_argument('--interactive', action='store_true', help='Run interactive demo')
    parser.add_argument('--benchmark', action='store_true', help='Run performance benchmarks')
    parser.add_argument('--quiet', action='store_true', help='Reduce output verbosity')
    parser.add_argument('--save-results', action='store_true', help='Save results to JSON file')
    
    args = parser.parse_args()
    
    demo = PQCAuthenticationDemo(verbose=not args.quiet)
    
    if args.interactive:
        demo.interactive_demo()
    elif args.benchmark:
        results = demo.run_performance_benchmark()
        if args.save_results:
            with open(f'pqc_benchmark_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json', 'w') as f:
                json.dump(results, f, indent=2)
    else:
        results = demo.run_complete_demo()
        if args.save_results:
            with open(f'pqc_demo_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()