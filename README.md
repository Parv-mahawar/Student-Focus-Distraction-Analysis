# FocusOne – Student Focus & Distraction Analysis

## Overview

FocusOne is a computer vision-based student monitoring prototype that analyzes observable facial and head behaviours during study sessions.

It aims to identify behavioural patterns associated with focus and distraction using real-time facial analysis.

## Features

- Real-time face landmark detection
- Head direction tracking
- Eye closure detection
- Head nod counting
- Focus and distraction score estimation
- Live monitoring dashboard
- Automatic CSV session reports

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## Project Structure

```text
FocusOne/
│
├── app.py
├── face_landmarker.task
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Parv-mahawar/Student-Focus-Distraction-Analysis.git
```

### 2. Navigate to the project folder

```bash
cd Student-Focus-Distraction-Analysis
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

## Limitations

Focus and distraction scores are heuristic estimates based on observable facial and head behaviours. They do not directly measure a student's actual mental concentration.

## Future Scope

- Improved phone detection integration
- More robust behavioural analysis
- Session analytics and visualization
- Machine learning-based temporal analysis

## Author

**Parv Mahawar**

B.Tech – Artificial Intelligence
