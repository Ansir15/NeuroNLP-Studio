qa_pipeline = None

def fallback_answer(context, question):
    question_words = {
        word.strip(".,?!:;()[]{}\"'").lower()
        for word in question.split()
        if len(word.strip(".,?!:;()[]{}\"'")) > 2
    }

    sentences = [
        sentence.strip()
        for sentence in context.replace("\n", " ").split(".")
        if sentence.strip()
    ]

    best_sentence = ""
    best_score = 0

    for sentence in sentences:
        sentence_words = {
            word.strip(".,?!:;()[]{}\"'").lower()
            for word in sentence.split()
        }
        score = len(question_words & sentence_words)

        if score > best_score:
            best_score = score
            best_sentence = sentence

    if best_sentence:
        return best_sentence

    return "Transformer model local cache mein available nahi hai. Internet/model download issue ki wajah se exact QA model load nahi ho saka."

def answer_question(context, question):
    global qa_pipeline

    if qa_pipeline is None:
        try:
            from transformers import pipeline

            qa_pipeline = pipeline(
                "question-answering",
                model="deepset/roberta-base-squad2",
                local_files_only=True
            )
        except Exception:
            return fallback_answer(context, question)

    result = qa_pipeline(
        question=question,
        context=context
    )

    return result["answer"]
