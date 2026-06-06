from flask import Flask, request, jsonify, render_template
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from thefuzz import fuzz
import numpy as np

app = Flask(__name__)

# Initialize the summarization model
print("Loading model... this may take a moment.")
summarizer = pipeline(model="sshleifer/distilbart-cnn-12-6")
print("Model loaded successfully!")

@app.route('/')
def home():
    # Flask looks for this inside the "templates" folder
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_text():
    try:
        # Use get_json(silent=True) to safely parse the payload
        data = request.get_json(silent=True)
        
        if data is None:
            return jsonify({'error': 'Invalid JSON payload. Ensure Content-Type is application/json.'}), 400

        original_text = data.get('text', '').strip()

        # Validation
        if not original_text or len(original_text.split()) < 30:
            return jsonify({'error': 'Please provide at least 30 words for a meaningful summary.'}), 400

        # Generate Summary
        summary_result = summarizer(original_text, max_length=130, min_length=30, do_sample=False)
        result_dict = summary_result[0]
        summary_text = result_dict.get('summary_text', result_dict.get('generated_text', ''))

        # Extract Keywords
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform([original_text])
        feature_names = vectorizer.get_feature_names_out()
        
        # Get top 5 keywords
        top_indices = np.argsort(tfidf_matrix.toarray()[0])[::-1][:5]
        keywords = [feature_names[i] for i in top_indices]

        # Calculate Similarity
        similarity_score = fuzz.token_set_ratio(original_text, summary_text)

        return jsonify({
            'summary': summary_text,
            'keywords': keywords,
            'similarity_score': similarity_score
        })

    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True)