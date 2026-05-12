#!/bin/bash
# Generate requirements.txt for Docker from Poetry dependencies
echo "Generating app/pipelines/requirements.txt..."
poetry export -f requirements.txt --output app/pipelines/requirements.txt --without-hashes
echo "Done."
