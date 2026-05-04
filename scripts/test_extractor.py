import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ml.preference_extractor import extract_preferences, format_confirmation

test_inputs = [
    'I want a romantic trip in Istanbul, moderate budget, I am vegetarian',
    'looking for adventure in Amman, cheap budget, halal food',
    'luxury experience in Dubai with my family',
    'cultural historical places in Cairo, gluten free options',
]

for text in test_inputs:
    print(f'\nInput: {text}')
    print('-' * 50)
    prefs = extract_preferences(text)
    print(format_confirmation(prefs))
    print()