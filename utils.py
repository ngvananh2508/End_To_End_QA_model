import collections
from tqdm.auto import tqdm
import numpy as np


def preprocess_training_data(dataset, tokenizer, MAX_LENGTH, STRIDE):
    questions = [q.strip() for q in dataset["question"]]

    inputs = tokenizer(
        questions, 
        dataset["context"],
        max_length=MAX_LENGTH,
        truncation="only_second",
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length"
    )

    offset_mapping = inputs.pop("offset_mapping")
    chunk_to_sample_mapping = inputs.pop("overflow_to_sample_mapping")

    answers = dataset["answers"]

    start_positions, end_positions = [], []

    for i, offset in enumerate(offset_mapping):
        sample_idx = chunk_to_sample_mapping[i]
        sequence_ids = inputs.sequence_ids(i)

        context_start = sequence_ids.index(1)
        context_end = len(sequence_ids) - 1 - sequence_ids[::-1].index(1)

        answer = answers[sample_idx]

        if len(answer["text"]) == 0:
            start_positions.append(0)
            end_positions.append(0)
            continue
        
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer['text'][0])
        
        if offset[context_start][0] > start_char or offset[context_end][1] < end_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)

            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)
    
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions

    return inputs

def preprocess_validation_data(dataset, tokenizer, MAX_LENGTH, STRIDE):
    questions = [q.strip() for q in dataset["question"]]

    tokenized = tokenizer(
        questions, 
        dataset["context"],
        max_length=MAX_LENGTH,
        truncation="only_second",
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length"
    )

    chunk_to_sample_map = tokenized.pop("overflow_to_sample_mapping")
    sample_ids = []

    for i in range(len(tokenized["input_ids"])):
        sample_idx = chunk_to_sample_map[i]
        sample_ids.append(dataset["id"][sample_idx])

        sequence_ids = tokenized.sequence_ids(i)
        offset = tokenized["offset_mapping"][i]

        tokenized["offset_mapping"][i] = [
            (o if sequence_ids[k] == 1 else None) for k, o in enumerate(offset)
        ]
    
    tokenized["sample_id"] = sample_ids

    return tokenized



def compute_metrics(start_logits, end_logits, features, examples, metric,
                    N_BEST, MAX_ANS_LENGTH):
    example_to_features = collections.defaultdict(list)
    for idx, feature in enumerate(features):
        example_to_features[feature["sample_id"]].append(idx)
    
    predicted_answers = []
    for example in tqdm(examples):
        example_id = example["id"]
        context = example["context"]
        answers = []

        for feature_index in example_to_features[example_id]:
            start_logit = start_logits[feature_index]
            end_logit = end_logits[feature_index]
            offsets = features[feature_index]["offset_mapping"]

            start_indexes = np.argsort(start_logit)[-1 : -N_BEST-1 : -1].tolist()
            end_indexes = np.argsort(end_logit)[-1 : -N_BEST - 1 : -1].tolist()

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if offsets[start_index] is None or offsets[end_index] is None:
                        continue
                    if end_index - start_index + 1 > MAX_ANS_LENGTH:
                        continue
                    text = context[offsets[start_index][0]:offsets[end_index][1]]
                    logit_score = start_logit[start_index] + end_logit[end_index]

                    answer ={
                        "text": text,
                        "logit_score": logit_score
                    }
                    answers.append(answer)
        if len(answers) > 0:
            best_answer = max(answers, key=lambda x: x["logit_score"])
            answer_dict = {
                "id": example_id,
                "prediction_text": best_answer["text"],
                "no_answer_probability": 1 - best_answer["logit_score"]
            }
        predicted_answers.append(answer_dict)

    theoretical_answers = [
        {"id": ex["id"], "answers": ex["answers"]} for ex in examples
    ]
    return metric.compute(predictions=predicted_answers, references=theoretical_answers)
