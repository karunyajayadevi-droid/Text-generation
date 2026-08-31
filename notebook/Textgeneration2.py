from transformers import pipeline

# Load GPT-2
generator = pipeline(
    "text-generation",
    model="gpt2"
)

prompt = "Artificial Intelligence is"

output = generator(
    prompt,
    max_new_tokens=50,
    temperature=0.7,
    top_k=50,
    do_sample=True
)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(output[0]["generated_text"])