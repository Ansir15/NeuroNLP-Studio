generator = None

def fallback_generation(text):
    return (
        f"{text} ... Transformer text-generation model abhi load nahi ho saka. "
        "Internet connection allow karke model download karein, phir full generated output milega."
    )

def generate_text(text):
    global generator

    if generator is None:
        try:
            from transformers import pipeline

            generator = pipeline(
                "text-generation",
                model="distilgpt2"
            )
        except Exception:
            return fallback_generation(text)

    output = generator(
        text,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.8,
        top_p=0.92,
        repetition_penalty=1.15,
        num_return_sequences=1,
        clean_up_tokenization_spaces=False
    )

    return output[0]["generated_text"]
