# MindCheck — Teen Stress Classifier ---Team 16

A Flask web app that uses a Random Forest model trained on the Teen Mental Health Dataset to classify whether a teen is likely stressed or not.

## Setup

```bash
pip install -r requirements.txt
```

Place `Teen_Mental_Health_Dataset.csv` in the same folder as `app.py`.

## Run

```bash
python app.py
```

# ML Docker App

## Run Locally Using Docker

```bash
git clone https://github.com/hariram-suresh/devops-project
cd <your-repo-folder>
docker build -t ml-app .
docker run -p 5000:5000 ml-app

Then open **http://localhost:5000** in your browser.

## How it works

- **Model**: Random Forest Classifier (150 trees), trained at startup
- **Target**: Combined stress + anxiety score > 10 → "Stressed"
- **Features**: Age, gender, daily social media hours, platform, sleep hours, screen time before sleep, academic performance, physical activity, social interaction level, anxiety level, addiction level
- **Accuracy**: ~73% on held-out test set

## API

`POST /predict` — accepts JSON body with all feature fields, returns:
```json
{
  "stressed": 1,
  "probability": 82.3,
  "top_factors": ["Anxiety Level", "Sleep Duration", "Social Media Usage"]
}
```
