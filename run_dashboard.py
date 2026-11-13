"""Convenience launcher script for the AI Cluster Scheduler Dashboard.

Usage:
    streamlit run dashboard/app.py
    OR
    python run_dashboard.py
"""

import sys
import subprocess
from pathlib import Path


def main():
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    print(f"Launching dashboard: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nDashboard closed.")


if __name__ == "__main__":
    main()
