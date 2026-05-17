#!/bin/bash
# Automated submission script for Orbit Wars

set -e

echo "======================================================================"
echo "ORBIT WARS - SUBMISSION HELPER"
echo "======================================================================"
echo ""

# Step 1: Update weights
echo "[1/5] Updating weights from training..."
if [ -f "../weights/strategic_best.pth" ]; then
    cp ../weights/strategic_best.pth strategic_best.pth
    echo "      OK - Weights updated"
else
    echo "      ERROR - ../weights/strategic_best.pth not found"
    echo "      Wait for training to complete first"
    exit 1
fi

# Step 2: Rebuild package
echo "[2/5] Rebuilding submission package..."
tar -czf submission.tar.gz main.py strategic_best.pth
echo "      OK - Package created: submission.tar.gz"

# Step 3: Test locally
echo "[3/5] Testing submission locally..."
python test_submission.py > test_results.txt 2>&1

# Check win rate from test results
WIN_RATE=$(grep "Win rate:" test_results.txt | awk '{print $3}' | cut -d'/' -f1)

if [ -z "$WIN_RATE" ]; then
    echo "      ERROR - Could not parse test results"
    cat test_results.txt
    exit 1
fi

echo "      Win rate: $WIN_RATE/5"

if [ "$WIN_RATE" -lt 3 ]; then
    echo "      WARNING - Win rate below 60%"
    echo "      Submission may not perform well"
    read -p "      Continue anyway? (y/n): " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "      OK - Win rate acceptable"
fi

# Step 4: Prompt for submission message
echo "[4/5] Preparing submission..."
read -p "      Enter submission message (or press Enter for default): " MESSAGE

if [ -z "$MESSAGE" ]; then
    MESSAGE="Strategic NN Agent - Auto-submission"
fi

echo "      Message: $MESSAGE"

# Step 5: Submit
echo "[5/5] Submitting to Kaggle..."
read -p "      Submit now? (y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    kaggle competitions submit orbit-wars -f submission.tar.gz -m "$MESSAGE"
    echo ""
    echo "======================================================================"
    echo "SUBMISSION COMPLETE!"
    echo "======================================================================"
    echo ""
    echo "Check your submission status:"
    echo "  kaggle competitions submissions orbit-wars"
    echo ""
    echo "View leaderboard:"
    echo "  kaggle competitions leaderboard orbit-wars"
else
    echo ""
    echo "Submission cancelled. To submit manually:"
    echo "  kaggle competitions submit orbit-wars -f submission.tar.gz -m \"$MESSAGE\""
fi
