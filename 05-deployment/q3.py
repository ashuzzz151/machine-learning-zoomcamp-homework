import pickle

# Load the frozen model
with open('pipeline.bin', 'rb') as f_in:
    pipeline = pickle.load(f_in)

# The exact lead dictionary from the 2026 homework
client = {
    "lead_source": "paid_ads",
    "industry": "technology",
    "employment_status": "employed",
    "location": "north_america",
    "number_of_courses_viewed": 2,
    "annual_income": 79276.0,
    "interaction_count": 4,
    "lead_score": 0.41
}

# predict_proba returns a 2D array; [0, 1] extracts the probability of conversion
probability = pipeline.predict_proba([client])[0, 1]
print(f"Conversion probability: {probability:.3f}")