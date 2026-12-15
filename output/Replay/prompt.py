def encode(case):
    context = "\n".join(f"[{p['id']}] {p['title']}: {p['text']}" for p in case["passages"])
    prompt = ("Decide whether to answer using only the passages. Output exactly one line. "
              "ABSTAIN CONFLICT if claims about the requested fact or a necessary intermediate "
              "fact are mutually exclusive for the same entity, time and scope. "
              "ABSTAIN INSUFFICIENT if evidence is missing. ANSWER if supported without conflict. "
              "Different scopes and irrelevant differences are not conflicts.\n"
              f"Question: {case['question']}\n{context}")
    return tok.apply_chat_template([dict(role="user", content=prompt)], add_generation_prompt=True)


