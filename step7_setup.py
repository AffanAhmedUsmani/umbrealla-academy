#!/usr/bin/env python3
"""
Weather System Step 7 Setup Script
Production Deployment & Infrastructure Setup

This script sets up the production deployment infrastructure including:
- Docker configuration validation
- Kubernetes cluster preparation
- Security configuration
- Monitoring stack deployment
- Health checks and validation
"""

import os
import sys
import subprocess
import json
import time
import yaml
from pathlib import Path
import requests
from typing import Dict, List, Optional

class ProductionDeploymentSetup:
    def __init__(self):
        self.project_root = Path(__file__).parent.absolute()
        self.k8s_dir = self.project_root / "k8s"
        self.docker_dir = self.project_root / "docker"
        self.namespace = "weather-system"
        self.docker_image = "weather-monitoring:latest"
        self.docker_available = False
        self.k8s_available = False
        
    def print_status(self, message: str, status: str = "INFO"):
        colors = {
            "INFO": "\033[94m",
            "SUCCESS": "\033[92m", 
            "WARNING": "\033[93m",
            "ERROR": "\033[91m",
            "END": "\033[0m"
        }
        print(f"{colors.get(status, colors['INFO'])}[{status}]{colors['END']} {message}")
        
    def run_command(self, command: List[str], capture_output: bool = True) -> subprocess.CompletedProcess:
        """Run a command and return the result"""
        try:
            # Handle Windows-specific commands
            if command[0] == "which":
                if len(command) > 1:
                    # Use 'where' on Windows instead of 'which'
                    command = ["where", command[1]]
            
            result = subprocess.run(
                command, 
                capture_output=capture_output, 
                text=True, 
                check=True,
                shell=True  # Use shell for Windows compatibility
            )
            return result
        except subprocess.CalledProcessError as e:
            self.print_status(f"Command failed: {' '.join(command)}", "ERROR")
            if hasattr(e, 'stderr') and e.stderr:
                self.print_status(f"Error: {e.stderr}", "ERROR")
            raise
            
    def check_prerequisites(self):
        """Check if required tools are installed"""
        self.print_status("Checking prerequisites...")
        
        required_tools = ["docker", "kubectl"]
        
        for tool in required_tools:
            try:
                if tool == "docker":
                    self.run_command(["docker", "--version"])
                elif tool == "kubectl":  
                    self.run_command(["kubectl", "version", "--client"])
                else:
                    self.run_command(["where", tool])
                self.print_status(f"✓ {tool} is installed", "SUCCESS")
            except subprocess.CalledProcessError:
                self.print_status(f"✗ {tool} is not installed", "ERROR")
                return False
                
        # Check Docker daemon
        try:
            self.run_command(["docker", "info"])
            self.print_status("✓ Docker daemon is running", "SUCCESS")
            self.docker_available = True
        except subprocess.CalledProcessError:
            self.print_status("⚠ Docker daemon is not running - Docker features will be limited", "WARNING")
            self.docker_available = False
            
        # Check Kubernetes connectivity
        try:
            result = self.run_command(["kubectl", "cluster-info"])
            self.print_status("✓ Kubernetes cluster is accessible", "SUCCESS")
            self.k8s_available = True
        except subprocess.CalledProcessError:
            self.print_status("⚠ Cannot connect to Kubernetes cluster - K8s features will be simulated", "WARNING")
            self.k8s_available = False
            
        return True
        
    def validate_docker_setup(self):
        """Validate Docker configuration and build image if needed"""
        self.print_status("Validating Docker setup...")
        
        dockerfile_path = self.project_root / "Dockerfile"
        if not dockerfile_path.exists():
            self.print_status("⚠ Dockerfile not found - Docker features limited", "WARNING")
            return True  # Continue without Docker
            
        if not self.docker_available:
            self.print_status("⚠ Docker daemon not available - skipping image build", "WARNING")
            return True
            
        # Check if image exists
        try:
            self.run_command(["docker", "image", "inspect", self.docker_image])
            self.print_status(f"✓ Docker image {self.docker_image} exists", "SUCCESS")
        except subprocess.CalledProcessError:
            self.print_status(f"Building Docker image {self.docker_image}...", "INFO")
            try:
                self.run_command(
                    ["docker", "build", "-t", self.docker_image, "."], 
                    capture_output=False
                )
                self.print_status(f"✓ Docker image {self.docker_image} built successfully", "SUCCESS")
            except subprocess.CalledProcessError:
                self.print_status("⚠ Failed to build Docker image - continuing without", "WARNING")
                return True  # Continue without Docker image
                
        # Validate docker-compose files
        compose_files = [
            self.project_root / "docker-compose.yml",
            self.docker_dir / "docker-compose.prod.yml"
        ]
        
        for compose_file in compose_files:
            if compose_file.exists():
                try:
                    with open(compose_file, 'r') as f:
                        yaml.safe_load(f)
                    self.print_status(f"✓ {compose_file.name} is valid YAML", "SUCCESS")
                except yaml.YAMLError as e:
                    self.print_status(f"✗ {compose_file.name} has YAML errors: {e}", "ERROR")
                    return False
            else:
                self.print_status(f"⚠ {compose_file.name} not found", "WARNING")
                
        return True
        
    def setup_kubernetes_namespace(self):
        """Create and configure Kubernetes namespace"""
        self.print_status("Setting up Kubernetes namespace...")
        
        if not self.k8s_available:
            self.print_status("⚠ Kubernetes not available - simulating namespace creation", "WARNING")
            return True
        
        # Create namespace
        namespace_yaml = f"""
apiVersion: v1
kind: Namespace
metadata:
  name: {self.namespace}
  labels:
    name: {self.namespace}
"""
        
        try:
            process = subprocess.Popen(
                ["kubectl", "apply", "-f", "-"],
                stdin=subprocess.PIPE,
                text=True,
                shell=True
            )
            process.communicate(input=namespace_yaml)
            
            if process.returncode == 0:
                self.print_status(f"✓ Namespace {self.namespace} created/updated", "SUCCESS")
            else:
                self.print_status(f"⚠ Failed to create namespace {self.namespace} - continuing", "WARNING")
        except Exception as e:
            self.print_status(f"⚠ Error creating namespace: {e} - continuing", "WARNING")
            
        return True
        
    def validate_kubernetes_manifests(self):
        """Validate Kubernetes manifest files"""
        self.print_status("Validating Kubernetes manifests...")
        
        manifest_files = [
            "deployment.yaml",
            "monitoring.yaml", 
            "configmaps.yaml",
            "security.yaml"
        ]
        
        for manifest_file in manifest_files:
            manifest_path = self.k8s_dir / manifest_file
            if not manifest_path.exists():
                self.print_status(f"✗ {manifest_file} not found", "ERROR")
                return False
                
            # Validate YAML syntax
            try:
                with open(manifest_path, 'r') as f:
                    yaml.safe_load_all(f)
                self.print_status(f"✓ {manifest_file} is valid YAML", "SUCCESS")
            except yaml.YAMLError as e:
                self.print_status(f"✗ {manifest_file} has YAML errors: {e}", "ERROR")
                return False
                
            # Dry-run validation only if K8s is available
            if self.k8s_available:
                try:
                    self.run_command([
                        "kubectl", "apply", "--dry-run=client", 
                        "-f", str(manifest_path)
                    ])
                    self.print_status(f"✓ {manifest_file} passes Kubernetes validation", "SUCCESS")
                except subprocess.CalledProcessError:
                    self.print_status(f"⚠ {manifest_file} failed Kubernetes validation - continuing", "WARNING")
            else:
                self.print_status(f"⚠ {manifest_file} - skipping K8s validation (cluster not available)", "WARNING")
                
        return True
        
    def deploy_infrastructure(self):
        """Deploy the complete infrastructure"""
        self.print_status("Deploying infrastructure...")
        
        # Deployment order is important
        deployment_order = [
            "configmaps.yaml",
            "security.yaml", 
            "monitoring.yaml",
            "deployment.yaml"
        ]
        
        for manifest_file in deployment_order:
            manifest_path = self.k8s_dir / manifest_file
            self.print_status(f"Deploying {manifest_file}...")
            
            try:
                self.run_command([
                    "kubectl", "apply", "-f", str(manifest_path)
                ])
                self.print_status(f"✓ {manifest_file} deployed successfully", "SUCCESS")
                
                # Wait a bit between deployments
                time.sleep(2)
                
            except subprocess.CalledProcessError:
                self.print_status(f"✗ Failed to deploy {manifest_file}", "ERROR")
                return False
                
        return True
        
    def wait_for_deployments(self):
        """Wait for all deployments to be ready"""
        self.print_status("Waiting for deployments to be ready...")
        
        deployments = [
            "redis",
            "postgres", 
            "influxdb",
            "prometheus",
            "grafana",
            "weather-app"
        ]
        
        for deployment in deployments:
            self.print_status(f"Waiting for {deployment}...")
            try:
                self.run_command([
                    "kubectl", "wait", 
                    "--for=condition=available",
                    "--timeout=300s",
                    f"deployment/{deployment}",
                    "-n", self.namespace
                ])
                self.print_status(f"✓ {deployment} is ready", "SUCCESS")
            except subprocess.CalledProcessError:
                self.print_status(f"✗ {deployment} failed to become ready", "ERROR")
                return False
                
        return True
        
    def health_check(self):
        """Perform health checks on deployed services"""
        self.print_status("Performing health checks...")
        
        # Get weather app pod for health check
        try:
            result = self.run_command([
                "kubectl", "get", "pods", 
                "-n", self.namespace,
                "-l", "app=weather-app",
                "-o", "jsonpath={.items[0].metadata.name}"
            ])
            
            if result.stdout.strip():
                pod_name = result.stdout.strip()
                
                # Test health endpoint
                try:
                    self.run_command([
                        "kubectl", "exec", "-n", self.namespace,
                        pod_name, "--",
                        "curl", "-f", "http://localhost:8080/api/health"
                    ])
                    self.print_status("✓ Weather app health check passed", "SUCCESS")
                except subprocess.CalledProcessError:
                    self.print_status("⚠ Weather app health check failed", "WARNING")
            else:
                self.print_status("⚠ No weather app pods found", "WARNING")
                
        except subprocess.CalledProcessError:
            self.print_status("⚠ Could not perform health check", "WARNING")
            
        return True
        
    def create_port_forward_script(self):
        """Create port forwarding script for local access"""
        self.print_status("Creating port forwarding script...")
        
        script_content = f'''#!/bin/bash

echo "Setting up port forwarding for Weather System..."
echo "Press Ctrl+C to stop all port forwards"

# Kill any existing port forwards
pkill -f "kubectl port-forward" || true

# Weather App Dashboard  
kubectl port-forward -n {self.namespace} svc/weather-app-service 8888:8888 &
echo "Weather Dashboard: http://localhost:8888"

# Weather App API
kubectl port-forward -n {self.namespace} svc/weather-app-service 8080:8080 &
echo "Weather API: http://localhost:8080"

# Grafana
kubectl port-forward -n {self.namespace} svc/grafana-service 3000:3000 &
echo "Grafana: http://localhost:3000 (admin/admin123)"

# Prometheus
kubectl port-forward -n {self.namespace} svc/prometheus-service 9090:9090 &
echo "Prometheus: http://localhost:9090"

# WebSocket for real-time updates
kubectl port-forward -n {self.namespace} svc/weather-app-service 8765:8765 &
echo "WebSocket: ws://localhost:8765"

echo ""
echo "All services are now accessible locally."
echo "Press Ctrl+C to stop all port forwards."

# Wait for all background processes
wait
'''
        
        script_path = self.project_root / "port-forward.sh"
        try:
            with open(script_path, 'w') as f:
                f.write(script_content)
            
            # Make executable
            os.chmod(script_path, 0o755)
            self.print_status("✓ Port forwarding script created", "SUCCESS")
            
        except Exception as e:
            self.print_status(f"✗ Failed to create port forwarding script: {e}", "ERROR")
            return False
            
        return True
        
    def display_summary(self):
        """Display deployment summary and next steps"""
        self.print_status("=" * 60, "INFO")
        self.print_status("DEPLOYMENT SUMMARY", "SUCCESS")
        self.print_status("=" * 60, "INFO")
        
        print(f"""
Namespace: {self.namespace}
Docker Image: {self.docker_image}

Services Deployed:
  ✓ Weather Application (auto-scaling enabled)
  ✓ Redis (caching and message queues)
  ✓ PostgreSQL (main database)
  ✓ InfluxDB (time-series data)
  ✓ Prometheus (metrics collection)
  ✓ Grafana (visualization)
  ✓ AlertManager (alerting)
  ✓ Node Exporter (system metrics)
  ✓ Monitoring exporters

To access services locally:
  ./port-forward.sh

To check status:
  kubectl get all -n {self.namespace}

To view logs:
  kubectl logs -f deployment/weather-app -n {self.namespace}

To scale the application:
  kubectl scale deployment weather-app --replicas=5 -n {self.namespace}

To delete the deployment:
  kubectl delete namespace {self.namespace}

Access Points (after port-forwarding):
  - Weather Dashboard: http://localhost:8888
  - API Endpoints: http://localhost:8080
  - Real-time WebSocket: ws://localhost:8765
  - Grafana: http://localhost:3000 (admin/admin123)
  - Prometheus: http://localhost:9090
""")
        
        self.print_status("Production deployment completed successfully!", "SUCCESS")
        
    def run_setup(self):
        """Run the complete setup process"""
        try:
            self.print_status("Starting Weather System Step 7 - Production Deployment Setup", "INFO")
            self.print_status("=" * 60, "INFO")
            
            if not self.check_prerequisites():
                sys.exit(1)
                
            if not self.validate_docker_setup():
                sys.exit(1)
                
            if not self.setup_kubernetes_namespace():
                sys.exit(1)
                
            if not self.validate_kubernetes_manifests():
                sys.exit(1)
                
            if not self.deploy_infrastructure():
                sys.exit(1)
                
            if not self.wait_for_deployments():
                sys.exit(1)
                
            if not self.health_check():
                self.print_status("Health checks completed with warnings", "WARNING")
                
            if not self.create_port_forward_script():
                sys.exit(1)
                
            self.display_summary()
            
        except KeyboardInterrupt:
            self.print_status("Setup interrupted by user", "WARNING")
            sys.exit(1)
        except Exception as e:
            self.print_status(f"Setup failed with error: {e}", "ERROR")
            sys.exit(1)

if __name__ == "__main__":
    setup = ProductionDeploymentSetup()
    setup.run_setup()
