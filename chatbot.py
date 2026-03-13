def generate_answer(caption, question):

    prompt = f"""
    Image description: {caption}
    User question: {question}

    Answer the question based on the image description.
    """

    return prompt