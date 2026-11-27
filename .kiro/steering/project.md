# Project steering — employee-attrition-mlops

UI rules:
- Streamlit multi-page app in dashboard/, Plotly for all charts.
- Risk colors: Low=#2ECC71, Medium=#F39C12, High=#E74C3C. Primary=#1F6FEB.
- All API calls go through dashboard/components/api_client.py only.
- Never crash the UI: every external call needs a timeout and error handling.
- No hardcoded URLs; use environment variables.
