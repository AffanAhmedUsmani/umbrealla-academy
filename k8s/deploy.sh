#!/bin/bash

# Weather System Kubernetes Deployment Script
# This script deploys the complete weather monitoring system to Kubernetes

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
NAMESPACE="weather-system"
DOCKER_IMAGE="weather-monitoring:latest"
KUBECTL_TIMEOUT="300s"

echo -e "${BLUE}=== Weather System Kubernetes Deployment ===${NC}"
echo ""

# Function to print status
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if command exists
check_command() {
    if ! command -v $1 &> /dev/null; then
        print_error "$1 is not installed. Please install it first."
        exit 1
    fi
}

# Function to wait for deployment
wait_for_deployment() {
    local deployment=$1
    local namespace=$2
    print_status "Waiting for deployment $deployment to be ready..."
    kubectl wait --for=condition=available --timeout=$KUBECTL_TIMEOUT deployment/$deployment -n $namespace
}

# Function to wait for pods
wait_for_pods() {
    local label=$1
    local namespace=$2
    print_status "Waiting for pods with label $label to be ready..."
    kubectl wait --for=condition=ready --timeout=$KUBECTL_TIMEOUT pod -l $label -n $namespace
}

# Check prerequisites
print_status "Checking prerequisites..."
check_command "kubectl"
check_command "docker"

# Check if kubectl is connected to a cluster
if ! kubectl cluster-info &> /dev/null; then
    print_error "kubectl is not connected to a Kubernetes cluster"
    exit 1
fi

print_status "Connected to Kubernetes cluster: $(kubectl config current-context)"

# Check if Docker image exists
if ! docker image inspect $DOCKER_IMAGE &> /dev/null; then
    print_warning "Docker image $DOCKER_IMAGE not found locally. Building it..."
    if [ -f "Dockerfile" ]; then
        docker build -t $DOCKER_IMAGE .
        print_status "Docker image built successfully"
    else
        print_error "Dockerfile not found. Please build the Docker image first."
        exit 1
    fi
fi

# Create namespace
print_status "Creating namespace $NAMESPACE..."
kubectl apply -f - <<EOF
apiVersion: v1
kind: Namespace
metadata:
  name: $NAMESPACE
  labels:
    name: $NAMESPACE
EOF

# Deploy ConfigMaps first
print_status "Deploying ConfigMaps..."
kubectl apply -f k8s/configmaps.yaml

# Deploy Security configurations
print_status "Deploying Security configurations..."
kubectl apply -f k8s/security.yaml

# Deploy Monitoring stack
print_status "Deploying Monitoring stack..."
kubectl apply -f k8s/monitoring.yaml

# Deploy main application and infrastructure
print_status "Deploying main application and infrastructure..."
kubectl apply -f k8s/deployment.yaml

# Wait for infrastructure components
print_status "Waiting for infrastructure components to be ready..."

print_status "Waiting for Redis..."
wait_for_deployment "redis" $NAMESPACE

print_status "Waiting for PostgreSQL..."
wait_for_deployment "postgres" $NAMESPACE

print_status "Waiting for InfluxDB..."
wait_for_deployment "influxdb" $NAMESPACE

print_status "Waiting for Prometheus..."
wait_for_deployment "prometheus" $NAMESPACE

print_status "Waiting for Grafana..."
wait_for_deployment "grafana" $NAMESPACE

print_status "Waiting for main application..."
wait_for_deployment "weather-app" $NAMESPACE

# Check if all pods are running
print_status "Checking pod status..."
kubectl get pods -n $NAMESPACE

# Create port-forward commands for local access
print_status "Setting up port forwarding for local access..."

# Create a script for port forwarding
cat > port-forward.sh << EOF
#!/bin/bash
echo "Setting up port forwarding for Weather System..."
echo "Press Ctrl+C to stop all port forwards"

# Kill any existing port forwards
pkill -f "kubectl port-forward" || true

# Weather App Dashboard
kubectl port-forward -n $NAMESPACE svc/weather-app-service 8888:8888 &
echo "Weather Dashboard: http://localhost:8888"

# Weather App API
kubectl port-forward -n $NAMESPACE svc/weather-app-service 8080:8080 &
echo "Weather API: http://localhost:8080"

# Grafana
kubectl port-forward -n $NAMESPACE svc/grafana-service 3000:3000 &
echo "Grafana: http://localhost:3000 (admin/admin123)"

# Prometheus
kubectl port-forward -n $NAMESPACE svc/prometheus-service 9090:9090 &
echo "Prometheus: http://localhost:9090"

# Wait for all background processes
wait
EOF

chmod +x port-forward.sh

# Test connectivity
print_status "Testing connectivity..."
sleep 10

# Check if services are responding
WEATHER_APP_POD=$(kubectl get pods -n $NAMESPACE -l app=weather-app -o jsonpath="{.items[0].metadata.name}")
if [ ! -z "$WEATHER_APP_POD" ]; then
    print_status "Testing weather app health endpoint..."
    kubectl exec -n $NAMESPACE $WEATHER_APP_POD -- curl -f http://localhost:8080/api/health || print_warning "Health check failed"
fi

# Display deployment summary
echo ""
echo -e "${GREEN}=== Deployment Summary ===${NC}"
echo ""
echo "Namespace: $NAMESPACE"
echo "Services deployed:"
echo "  - Weather Application (3 replicas)"
echo "  - Redis (caching and queues)"
echo "  - PostgreSQL (main database)"
echo "  - InfluxDB (time-series data)"
echo "  - Prometheus (metrics collection)"
echo "  - Grafana (visualization)"
echo "  - AlertManager (alerting)"
echo "  - Node Exporter (system metrics)"
echo "  - Redis Exporter (Redis metrics)"
echo "  - Postgres Exporter (PostgreSQL metrics)"
echo ""
echo "To access the services locally, run:"
echo "  ./port-forward.sh"
echo ""
echo "To check the status:"
echo "  kubectl get all -n $NAMESPACE"
echo ""
echo "To view logs:"
echo "  kubectl logs -f deployment/weather-app -n $NAMESPACE"
echo ""
echo "To scale the application:"
echo "  kubectl scale deployment weather-app --replicas=5 -n $NAMESPACE"
echo ""
echo "To delete the deployment:"
echo "  kubectl delete namespace $NAMESPACE"
echo ""

# Display service endpoints
print_status "Service endpoints:"
kubectl get svc -n $NAMESPACE

# Display ingress information
if kubectl get ingress -n $NAMESPACE &> /dev/null; then
    echo ""
    print_status "Ingress endpoints:"
    kubectl get ingress -n $NAMESPACE
fi

print_status "Deployment completed successfully!"
print_status "Run './port-forward.sh' to access services locally"
