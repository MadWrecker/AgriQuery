
"""
AgriQuery - GPU-Accelerated RAG Generator
Model: Qwen2.5-0.5B-Instruct
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class AgriQueryGenerator:

    def __init__(self):

        self.model_name = "Qwen/Qwen2.5-0.5B-Instruct"

        # Select GPU when CUDA is available.
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # FP16 reduces GPU memory consumption.
        self.dtype = (
            torch.float16
            if self.device.type == "cuda"
            else torch.float32
        )

        print("Loading AgriQuery generation model...")
        print(f"Selected device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype
        )

        self.model.to(self.device)
        self.model.eval()

        print(f"Generation model loaded on {self.device}.")

        if self.device.type == "cuda":
            print(
                "GPU:",
                torch.cuda.get_device_name(0)
            )

            print(
                "Allocated GPU memory:",
                round(
                    torch.cuda.memory_allocated(0) / 1024**3,
                    2
                ),
                "GB"
            )

    def generate_answer(
        self,
        question,
        retrieved_documents,
        language="English"
    ):

        if not question.strip():
            return "Please enter an agricultural question."

        if not retrieved_documents:
            return (
                "No relevant agricultural information "
                "was found in the knowledge base."
            )

        context = ""

        for i, document in enumerate(
            retrieved_documents, start=1
        ):

            title = document.get(
                "title", "Unknown document"
            )

            source = document.get(
                "source_url", "Unknown source"
            )

            content = document.get("text", "")

            context += (
                f"\n[Source {i}]\n"
                f"Title: {title}\n"
                f"URL: {source}\n"
                f"Content: {content}\n"
            )

        system_prompt = f"""
You are AgriQuery, an agricultural information assistant.

Answer the user's question using ONLY the retrieved context.

Response language: {language}

Instructions:
1. Answer in {language}.
2. Do not invent agricultural facts.
3. If the context does not contain the answer, say so.
4. Explain the information clearly.
5. Do not invent pesticide doses or chemical treatments.
6. Mention uncertainty if the source is unclear.
7. Refer to supporting source numbers, such as [Source 1].
8. Do not present unsupported assumptions as facts.
"""

        user_prompt = f"""
Retrieved agricultural information:

{context}

User question:
{question}

Provide a clear answer based only on the retrieved information.
"""

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=250,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_tokens = outputs[
            :, inputs["input_ids"].shape[-1]:
        ]

        answer = self.tokenizer.decode(
            generated_tokens[0],
            skip_special_tokens=True
        ).strip()

        return answer
