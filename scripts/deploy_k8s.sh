#!/usr/bin/env bash
set -euo pipefail

# Build Docker image locally
echo "Building Docker image..."
docker build -t heart-disease-api:latest .

# Load image into Minikube (skip if using Docker Desktop Kubernetes)
if command -v minikube >/dev/null 2>&1; then
    echo "Loading image into Minikube..."
    minikube image load heart-disease-api:latest
fi

# Apply Kubernetes Deployment and Service manifests
echo "Applying Kubernetes manifests..."
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Wait for rollout and print status
echo "Waiting for deployment rollout..."
kubectl rollout status deployment/mlops-assignment-1 --timeout=120s

echo ""
kubectl get pods -l app=mlops-assignment-1
kubectl get svc mlops-assignment-1-service

# Print service URL if Minikube is available
if command -v minikube >/dev/null 2>&1; then
    echo ""
    echo "Access the API at:"
    minikube service mlops-assignment-1-service --url
fi
