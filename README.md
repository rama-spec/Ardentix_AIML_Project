Ardentix AI/ML Internship Project 
Multi-Class Text Classification System
I'm Actually Not that Great in Naming Projects except for Var, So I just Named it as Ardentix ML Project!

Brief Explanatiion about the Project :
The system classifies raw input text into one of 14 structured DBpedia categories using a complete machine learning pipeline including:

- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression classification
- Probability-based ranking
- Streamlit deployment interface

- The model was trained using the DBpedia 14-class dataset, a large-scale structured text dataset containing categorized textual descriptions.

- 560,000 training samples
- 70,000 test samples
- 14 semantic categories
Company
- EducationalInstitution
- Artist
- Athlete
- OfficeHolder
- Building
- Film
- WrittenWork
- And others

 
If we Talk about the ML Pipeline, Initially reg the Text Processing, I removed the non-alphabetical characters and lowercasing
For the Feature Engineering, TF-IDF Method as it is great in Information retrieval and text classification and docs clustering.
Initially I chose the Multinomial Naive Bias but switched to Logistic Regression Because it has Better Performance , Stable Probability Outputs and Strong Multi-class Classification Capability ( That's exactly What I Needed to do this Project) 

Regarding the Model Performamnce, Evaluation metrics used:
- Accuracy
- Precision
- Recall
- F1-Score
Logistic Regression achieved strong multi-class performance across 14 categories.

Probability-based outputs allow:
- Confidence scoring
- Top-3 ranked predictions
- Improved interpretability
The trained model and vectorizer were serialized using `pickle` and integrated into a Streamlit-based web interface. I Hosted it Locally and will Deploy it on Render. Will also Include the Deployment Link.

In this Repo, I have also Uploaded some Images during the Training Process, Just Checkout that Too!

If you wanna run this,
Simply clone my repo and install the dependencies
Then, Run the Streamlit application (app.py)

It will Open in Browser in Local host 8501

Else Just simply refer to the Deployed Link.
