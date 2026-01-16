Health Analytics Dashboard
🏥 Development of a User-Centered Health Data Dashboard with Predictive Analytics for Disease Trend Monitoring
📋 Project Overview
This project is an MSc Dissertation in Big Data Analytics at Sheffield Hallam University, focusing on the development of an interactive health analytics dashboard for monitoring dengue fever trends across multiple countries. The dashboard integrates predictive analytics using machine learning models (Prophet and XGBoost) to forecast dengue cases, providing public health officials with actionable insights for proactive decision-making.

👥 Project Team
Student: Kehinde Olatunde Oni (k.oni@student.shu.ac.uk)

Supervisor: Samuel Lee

Institution: Sheffield Hallam University

Academic Year: 2023-2024

✨ Key Features
📊 Interactive Visualizations
Time series charts with actual vs predicted dengue cases

Model performance comparison (Prophet vs XGBoost)

Feature importance analysis using SHAP values

Future forecasting with confidence intervals

Multi-country comparison analysis

🤖 Predictive Analytics
Prophet Model: Facebook's time series forecasting

XGBoost Model: Gradient boosting for complex patterns

Ensemble Approach: Combined predictions for accuracy

Explainable AI: SHAP-based model interpretability

52-week forecasts: Future trend predictions

🌍 Country Coverage
Brazil: 416 data points (2015-2023)

Mexico: 676 data points (2003-2023)

Philippines: 147 data points (2013-2023)

Thailand: 841 data points (2009-2025)

🎨 User Experience
Modern, responsive design with excellent contrast

Dark/Light theme support

Interactive filters and controls

Real-time data updates

Export functionality (CSV, JSON, Images)

Keyboard shortcuts

🏗️ Project Structure

health-analytics-dashboard/
├── app.py                    # Main Flask application
├── requirements.txt          # Python dependencies
├── Procfile                  # Heroku deployment
├── runtime.txt              # Python version
├── .env.example             # Environment configuration
│
├── utils/                   # Utility modules
│   ├── __init__.py
│   ├── data_loader.py      # Data loading utilities
│   ├── visualization.py    # Chart generation
│   ├── predictions.py      # Model predictions
│   └── validation.py       # Data validation
│
├── templates/              # HTML templates
│   ├── base.html          # Base template
│   ├── index.html         # Home page
│   ├── dashboard.html     # Main dashboard
│   ├── models.html        # Model comparison
│   ├── countries.html     # Country analysis
│   ├── explanations.html  # Model explanations
│   ├── about.html         # Project information
│   ├── 404.html           # Error page
│   └── 500.html           # Server error
│
├── static/                # Static assets
│   ├── css/
│   │   ├── style.css     # Main styles
│   │   └── dashboard.css # Dashboard styles
│   ├── js/
│   │   ├── main.js       # Core functionality
│   │   ├── dashboard.js  # Dashboard logic
│   │   ├── charts.js     # Chart utilities
│   │   └── interactivity.js # Interactive features
│   └── images/
│       └── logo.png      # Dashboard logo
│
└── results/              # Model results (not in repo)
    ├── models/           # Trained models & predictions
    ├── figures/          # Generated charts
    └── *.csv            # Data files

    