#!/bin/bash

echo "🔧 Setting up Feast Feature Store"
echo "======================================"

cd feature_repo

# Clean old data
rm -rf data/
mkdir -p data

# Create __init__.py
touch __init__.py

echo ""
echo "📝 Applying Feast features..."
feast apply

echo ""
echo "💾 Materializing features..."
feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)

cd ..

echo ""
echo "✅ Feast setup complete!"
echo ""
echo "Files created:"
echo "  - feature_repo/data/registry.db"
echo "  - feature_repo/data/online_store.db"

