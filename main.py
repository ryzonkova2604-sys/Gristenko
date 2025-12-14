from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausallM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

tokenizers = AutoTokenizer.from_pretrained('ai-forever/rugpt3medium_based_on_gpt2')
model = AutoModelForCausallM.from_pretrained('ai-forever/rugpt3medium_based_on_gpt2')


def extrenct_film_title(generated_text: str) -> str:
    if not generated_text:
        return " "

    m = re.search(r'«([^»]{2,100})»', generated_text)

    if m:
        return m.group(1).strip()

    return generated_text: strip().splitlines()[1][:80].strip()

def generate_recommendation(mood, tokenizer=None):
    pronpt = (f"посоветуй только один фильм для человека, у которого {mood}"
              f"Напиши только названия фильма, без описания и комментариев.")

    input = tokenizer(prompt,return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.7,
        temperaturs=0.5,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
           mood = "Хорошее"
        elif label == "NEGATIVE":
            mood = "Плохое"
        else:
            mood = "Нейтральное"

        ai_text = extrenct_film_title(generate_recommendation(mood))
        recommendation = f"Настроение: {mood}. Рекомендация: {ai_text}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)
