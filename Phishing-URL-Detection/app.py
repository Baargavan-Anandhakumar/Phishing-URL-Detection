# Importing required libraries
from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from sklearn import metrics 
import warnings
import pickle

# Suppress warnings
warnings.filterwarnings('ignore')

# Import FeatureExtraction class from feature module
from feature import FeatureExtraction

# Load the model from the pickle file
file = open("model.pkl","rb")
gbc = pickle.load(file)
file.close()

# Create a Flask app
app = Flask(__name__)

# Define the route for the home page
@app.route("/", methods=["GET", "POST"])
def index():
    # If the request method is POST (i.e., the form was submitted)
    if request.method == "POST":
        # Get the URL from the form
        url = request.form["url"]
        
        # Create an instance of the FeatureExtraction class with the provided URL
        obj = FeatureExtraction(url)
        
        # Extract features and reshape for prediction
        x = np.array(obj.getFeaturesList()).reshape(1, 30)
        
        # Predict whether the URL is safe or unsafe
        y_pred = gbc.predict(x)[0]
        
        # Probability of being a phishing site
        y_pro_phishing = gbc.predict_proba(x)[0, 0]
        
        # Probability of being a non-phishing site
        y_pro_non_phishing = gbc.predict_proba(x)[0, 1]
        
        # Render the template with the result
        return render_template('index.html', xx=round(y_pro_non_phishing, 2), url=url)

    # Render the home page if the request method is not POST
    return render_template("index.html", xx=-1)

# Run the Flask app
if __name__ == "__main__":
    app.run(debug=False)
