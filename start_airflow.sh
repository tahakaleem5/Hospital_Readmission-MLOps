#!/usr/bin/env bash
# ==============================================================================
# Helper Script to Launch Apache Airflow via Docker Compose
# ==============================================================================

set -e

# Detect Docker CLI location if not in standard PATH
if ! command -v docker &> /dev/null; then
    if [ -x "/usr/local/bin/docker" ]; then
        export PATH="/usr/local/bin:$PATH"
    elif [ -x "/opt/homebrew/bin/docker" ]; then
        export PATH="/opt/homebrew/bin:$PATH"
    elif [ -x "/Applications/Docker.app/Contents/Resources/bin/docker" ]; then
        export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
    elif [ -x "$HOME/.docker/bin/docker" ]; then
        export PATH="$HOME/.docker/bin:$PATH"
    fi
fi

if ! command -v docker &> /dev/null; then
    echo "❌ Error: Docker is not installed or not in PATH."
    echo "👉 Please make sure Docker Desktop for Mac is opened and running."
    exit 1
fi

echo "======================================================================"
echo " 🌪️  STARTING APACHE AIRFLOW PRODUCTION STACK (DOCKER COMPOSE)"
echo "======================================================================"

# Determine compose command (docker compose vs docker-compose)
if docker compose version &> /dev/null; then
    COMPOSE_CMD="docker compose"
elif command -v docker-compose &> /dev/null; then
    COMPOSE_CMD="docker-compose"
else
    echo "❌ Error: Neither 'docker compose' nor 'docker-compose' was found."
    exit 1
fi

echo "▶ Pulling / Starting Airflow services using: $COMPOSE_CMD -f docker-compose-airflow.yml up -d"
$COMPOSE_CMD -f docker-compose-airflow.yml up -d

echo ""
echo "======================================================================"
echo " 🎉 APACHE AIRFLOW IS RUNNING!"
echo "======================================================================"
echo " 🌐 Web UI URL   : http://localhost:8080"
echo " 👤 Username     : airflow"
echo " 🔑 Password     : airflow"
echo " 📋 DAG ID       : hospital_readmission_etl_mlops_pipeline"
echo "======================================================================"
echo "Tip: It may take ~20-30 seconds for the webserver container to initialize."

