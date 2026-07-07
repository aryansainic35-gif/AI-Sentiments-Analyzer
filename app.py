from transformers import pipeline

classifier = pipeline("sentiment-analysis")

print("=== AI Sentiments Analyzer ===")

while True:
    text = input("\nEnter a sentence (or type 'exit' to quite):")

    if text.lower() == "exit":
        print("Goodbye!")
        break

    result = classifier(text)

    print("\mSentiment:", result[0]["label"])
    print("Confidence:", round(result[0]["score"]*100, 2), "%")