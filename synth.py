import os
import random
import re
import time

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ===== USER MODIFIABLE VARIABLES =====
# Make seed dataset path absolute, relative to this script (not the terminal CWD)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Fallback for interactive environments where __file__ may not be defined
    SCRIPT_DIR = os.getcwd()

SEED_DATASET = os.path.join(SCRIPT_DIR, "survey lung cancer.csv")
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "synthetic_lung_cancer.csv")
NUM_ROWS = 4000  # Start small, then scale up!
OLLAMA_URL = r"http://localhost:11434/api/generate"
OLLAMA_MODEL = r"llama3:latest"
TIMEOUT_SECONDS = 90
MAX_RETRIES = 3
APPEND_TO_CSV = True  # Set to True to append, False to overwrite
REPEAT_FRACTION = (
    0.10  # Approximate fraction of records that should be repeats (naturalized)
)


def clean_clinical_note(raw_note):
    """
    Clean the clinical note by removing unnecessary prefixes and formatting
    """
    if not raw_note:
        return "Clinical note generation failed."

    # Remove common prefixes that the LLM adds
    prefixes_to_remove = [
        r"Here is a realistic,?\s*de-identified clinical note[^:]*:\s*",
        r"Here is a realistic clinical note[^:]*:\s*",
        r"Here is a clinical note[^:]*:\s*",
        r"Clinical Note[^:]*:\s*",
        r"\*\*Clinical Note\*\*\s*",
        r"Patient Encounter\s*",
        r"\*\*Patient Encounter\*\*\s*",
        r"Here's a clinical note[^:]*:\s*",
        r"Below is a clinical note[^:]*:\s*",
    ]

    cleaned_note = raw_note
    for prefix_pattern in prefixes_to_remove:
        cleaned_note = re.sub(prefix_pattern, "", cleaned_note, flags=re.IGNORECASE)

    # Remove trailing instructions or notes
    suffixes_to_remove = [
        r"\s*Let me know if this meets your requirements!?",
        r"\s*Note: [^.]*\.",
        r"\s*Please note that [^.]*\.",
        r"\s*I tried to [^.]*\.",
        r"\s*I've [^.]*\.",
        r"\s*The numbers [^.]*\.",
    ]

    for suffix_pattern in suffixes_to_remove:
        cleaned_note = re.sub(suffix_pattern, "", cleaned_note, flags=re.IGNORECASE)

    # Remove quotes if the entire note is wrapped in quotes
    cleaned_note = re.sub(r'^"(.*)"$', r"\1", cleaned_note.strip())

    # Clean up extra whitespace
    cleaned_note = " ".join(cleaned_note.split())

    # Remove any remaining asterisks or markdown formatting
    cleaned_note = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned_note)
    cleaned_note = re.sub(r"\*([^*]+)\*", r"\1", cleaned_note)

    return (
        cleaned_note.strip()
        if cleaned_note.strip()
        else "Clinical note generation failed."
    )


def generate_clinical_note(row, retries=MAX_RETRIES):
    """
    Generate a realistic clinical note for a non-smoking patient using Ollama LLM.
    Improved prompt encourages varied openings and uses any pre-composed CLINICAL_ISSUES (which already include durations).
    """
    age = row.get("AGE", "adult")
    gender = str(row.get("GENDER", "patient")).lower()

    # If the calling code provided pre-formatted issues (with durations), prefer that.
    clinical_issues = row.get("CLINICAL_ISSUES")
    issues_section = (
        f"Specific issues and durations: {clinical_issues}."
        if clinical_issues
        else "Provide the patient's main issues briefly."
    )

    # Prompt asks the model to vary phrasing, avoid repetitive templates, and include durations when provided.
    prompt = f"""Write a concise clinical chart note (2-3 sentences) for this patient. Use varied, natural clinical language — do NOT always start with the same phrase. If a 'Specific issues and durations' sentence is provided, incorporate it naturally and keep durations as-is. Keep the note de-identified and clinical.

Patient: {age}-year-old {gender}, never-smoker.
{issues_section}

Do not include headers or labels. Examples of varied openings you can use (do not repeat verbatim every time): 'The patient reports', 'On exam', 'History reveals', 'Patient endorses', 'Evaluation demonstrates'.
Write only the clinical note content."""

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.9, "top_p": 0.95},
                },
                timeout=TIMEOUT_SECONDS,
            )

            response.raise_for_status()
            result = response.json()

            if "response" in result:
                raw_note = result["response"].replace("\n", " ").strip()
                cleaned_note = clean_clinical_note(raw_note)

                # If the cleaned note is still very similar to a disallowed template, add a tiny variation
                if cleaned_note.lower().startswith(
                    "patient presents with"
                ) or cleaned_note.lower().startswith("patient presents:"):
                    # prefer different opening
                    cleaned_note = cleaned_note.replace(
                        "Patient presents with", "The patient reports", 1
                    )
                return cleaned_note

        except requests.exceptions.Timeout:
            pass
        except requests.exceptions.RequestException:
            pass
        except Exception:
            pass

        if attempt < retries:
            time.sleep(3)

    # On repeated failure, return a randomized fallback note that still contains key features
    fallbacks = [
        f"The patient is a {age}-year-old {gender} never-smoker with symptoms suggestive of lung cancer. {clinical_issues or ''}.",
        f"History reveals a {age}-year-old {gender} never-smoker presenting with respiratory complaints. {clinical_issues or ''}.",
        f"Evaluation of a {age}-year-old {gender} never-smoker shows symptoms concerning for lung malignancy. {clinical_issues or ''}.",
    ]
    return random.choice(fallbacks)


def load_and_prepare_seed(file_path):
    """
    Load the seed dataset and convert all patients to non-smokers
    """
    print(f"📂 Loading seed dataset from: {file_path}")

    try:
        df = pd.read_csv(file_path)
        print(f"  ✅ Loaded {len(df)} rows with columns: {list(df.columns)}")

        # Convert all smokers to non-smokers (SMOKING = 0)
        original_smokers = df["SMOKING"].sum()
        df["SMOKING"] = 0
        print(
            f"  🚭 Converted {original_smokers} smokers/former-smokers to non-smokers"
        )

        return df

    except FileNotFoundError:
        print(f"  ❌ Error: File '{file_path}' not found!")
        raise
    except Exception as e:
        print(f"  ❌ Error loading dataset: {e}")
        raise


def sample_synthetic_row(seed_df):
    """
    Create a synthetic row by sampling from seed data with small variations
    """
    # Sample a random row from the seed dataset
    base_row = seed_df.sample(n=1).iloc[0].copy()

    # Add small age variation for realism (±5 years, clamped to reasonable range)
    current_age = int(base_row["AGE"])
    age_variation = random.randint(-5, 5)
    new_age = np.clip(current_age + age_variation, 25, 85)
    base_row["AGE"] = int(new_age)

    # Ensure smoking is still 0 (non-smoker)
    base_row["SMOKING"] = 0

    return base_row


def test_ollama_connection():
    """
    Test if Ollama is accessible and responsive
    """
    print("🔍 Testing Ollama connection...")

    try:
        test_response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": "Say hello in one word.",
                "stream": False,
            },
            timeout=30,
        )

        if test_response.status_code == 200:
            result = test_response.json()
            if "response" in result:
                print("  ✅  Ollama connection successful!")
                print(f"  📝  Test response: {result['response'].strip()}")
                return True
            else:
                print("  ⚠️  Ollama responded but no 'response' field found")
                return False
        else:
            print(f"  ❌  Ollama returned status code: {test_response.status_code}")
            return False

    except Exception as e:
        print(f"  ❌  Ollama connection failed: {e}")
        return False


def main():
    """
    Main function to generate synthetic lung cancer dataset
    """
    print("🫁 Synthetic Lung Cancer Dataset Generator for Non-Smokers")
    print("=" * 60)

    # Test Ollama connection first
    if not test_ollama_connection():
        print("\n❌ Cannot proceed without working Ollama connection.")
        print("💡 Make sure your Ollama container is running and the model is loaded.")
        return

    # Load seed dataset
    try:
        seed_df = load_and_prepare_seed(SEED_DATASET)
    except Exception:
        return

    # Prepare output columns (original + subject_id + visit_date + clinical_notes)
    output_columns = (
        ["subject_id", "visit_date"] + list(seed_df.columns) + ["clinical_notes"]
    )

    print(f"\n🔄 Generating {NUM_ROWS} synthetic patient records...")
    print("-" * 50)

    # Generate synthetic data
    synthetic_data = []

    def random_visit_date():
        # Generate a random date in the last 5 years
        import datetime

        now = datetime.datetime.now()
        days_ago = random.randint(0, 5 * 365)
        visit = now - datetime.timedelta(
            days=days_ago, hours=random.randint(0, 23), minutes=random.randint(0, 59)
        )
        return visit.strftime("%H:%M %d:%m:%Y")

    def random_duration():
        # Return a random duration string like '2 weeks', '5 days', '3 months'
        units = ["days", "weeks", "months", "years"]
        unit = random.choice(units)
        if unit == "days":
            num = random.randint(2, 30)
        elif unit == "weeks":
            num = random.randint(2, 12)
        elif unit == "months":
            num = random.randint(2, 12)
        else:
            num = random.randint(2, 5)
        return f"{num} {unit}"

    def generate_clinical_note_with_durations(row):
        # Expanded pool of lung cancer-related clinical issues
        all_issues = [
            "yellow fingers",
            "anxiety",
            "fatigue",
            "wheezing",
            "coughing",
            "shortness of breath",
            "chest pain",
            "swallowing difficulty",
            "hemoptysis",
            "weight loss",
            "clubbing of fingers",
            "hoarseness",
            "recurrent respiratory infections",
            "pleuritic pain",
            "shoulder pain",
            "bone pain",
            "headache",
            "dizziness",
            "paraneoplastic syndrome",
            "hypercalcemia",
            "hyponatremia",
            "night sweats",
            "loss of appetite",
            "fever",
            "persistent pneumonia",
            "SVC syndrome",
            "facial swelling",
            "dysphonia",
            "fatigue",
            "back pain",
            "unintentional weight loss",
            "anemia",
            "digital clubbing",
            "peripheral edema",
        ]
        # Randomly select 4-7 issues for this patient
        num_issues = random.randint(4, 7)
        chosen_issues = random.sample(all_issues, num_issues)
        # Always include durations
        symptom_strs = [
            f"{issue} (since {random_duration()})" for issue in chosen_issues
        ]
        # Compose a prompt for the LLM using these issues
        prompt_issues = ", ".join(symptom_strs)
        base_note = generate_clinical_note({**row, "CLINICAL_ISSUES": prompt_issues})
        if base_note == "Clinical note generation failed after all retries.":
            base_note = f"Patient presents with: {prompt_issues}. Physical exam reveals findings consistent with lung cancer. Current diagnosis: Stage unknown non-small cell lung cancer."
        return f"{base_note} Symptoms: {prompt_issues}."

    try:
        with tqdm(
            total=NUM_ROWS,
            desc="Generating patients",
            unit="patient",
            dynamic_ncols=True,
            leave=True,
            ncols=80,
        ) as pbar:
            # Determine how many records should be repeats (naturalized)
            repeat_count = int(NUM_ROWS * REPEAT_FRACTION)
            unique_count = NUM_ROWS - repeat_count

            # Map to store base patient rows for each unique subject_id
            base_rows = {}

            # Generate unique patients with sequential integer subject_id starting at 1
            for subject_id in range(1, unique_count + 1):
                patient_row = sample_synthetic_row(seed_df)
                # Store a copy of the base row for potential repeats
                base_rows[subject_id] = patient_row.copy()

                visit_date = random_visit_date()
                clinical_note = generate_clinical_note_with_durations(patient_row)

                complete_row = (
                    [subject_id, visit_date]
                    + list(patient_row.values)
                    + [clinical_note]
                )
                synthetic_data.append(complete_row)
                pbar.update(1)

            # Create repeat visits by sampling existing subject_ids (naturalized/random)
            for _ in range(repeat_count):
                subject_id = random.randint(1, unique_count)
                base_row = base_rows[subject_id].copy()

                # Occasionally allow a tiny, natural variation (e.g., minor age rounding)
                if random.random() < 0.2:
                    base_row["AGE"] = int(
                        np.clip(base_row["AGE"] + random.randint(-1, 1), 25, 85)
                    )

                visit_date = random_visit_date()
                clinical_note = generate_clinical_note_with_durations(base_row)

                complete_row = (
                    [subject_id, visit_date] + list(base_row.values) + [clinical_note]
                )
                synthetic_data.append(complete_row)
                pbar.update(1)

            # Shuffle rows to distribute repeats naturally across the dataset
            random.shuffle(synthetic_data)
    except KeyboardInterrupt:
        tqdm.write(
            "\n⚠️  KeyboardInterrupt detected. Saving partial data to temp_partial_output.csv..."
        )
        temp_path = r"temp_partial_output.csv"
        try:
            output_df = pd.DataFrame(synthetic_data, columns=output_columns)
            if os.path.exists(temp_path):
                existing_df = pd.read_csv(temp_path)
                output_df = pd.concat([existing_df, output_df], ignore_index=True)
            output_df.to_csv(temp_path, index=False)
            tqdm.write(f"  ⚠️  Partial data saved to: {temp_path}")
            tqdm.write("\n📊 Dataset Summary:")
            tqdm.write(f"  • Total patients: {len(output_df)}")
            tqdm.write(f"  • Male patients: {(output_df['GENDER'] == 'M').sum()}")
            tqdm.write(f"  • Female patients: {(output_df['GENDER'] == 'F').sum()}")
            tqdm.write(
                f"  • Patients with lung cancer: {(output_df['LUNG_CANCER'] == 'YES').sum()}"
            )
            tqdm.write(
                f"  • Patients without lung cancer: {(output_df['LUNG_CANCER'] == 'NO').sum()}"
            )
            tqdm.write(
                f"  • Age range: {output_df['AGE'].min()}-{output_df['AGE'].max()} years"
            )
            tqdm.write(
                f"  • All patients are non-smokers: {(output_df['SMOKING'] == 0).all()}"
            )
            tqdm.write("\n📝 Sample Clinical Notes:")
            for i, note in enumerate(output_df["clinical_notes"].head(3), 1):
                tqdm.write(f"  {i}. {note}")
        except Exception as temp_e:
            tqdm.write(f"  ❌ Failed to save partial data to temp file: {temp_e}")
        return

    # Convert synthetic data to DataFrame
    synthetic_df = pd.DataFrame(synthetic_data, columns=output_columns)

    # Save to CSV
    if APPEND_TO_CSV and os.path.exists(OUTPUT_CSV):
        # Append mode: load existing data, concatenate, and save
        try:
            existing_df = pd.read_csv(OUTPUT_CSV)
            combined_df = pd.concat([existing_df, synthetic_df], ignore_index=True)
            combined_df.to_csv(OUTPUT_CSV, index=False)
            print(
                f"📈 Appended {len(synthetic_df)} rows to existing file: {OUTPUT_CSV}"
            )
        except Exception as e:
            print(f"  ❌ Error appending to CSV: {e}")
            try:
                # Fallback: save synthetic data to a new file
                synthetic_df.to_csv(r"fallback_synthetic_lung_cancer.csv", index=False)
                print(
                    "  ⚠️  Error encountered. "
                    "Saved synthetic data to fallback file: fallback_synthetic_lung_cancer.csv"
                )
            except Exception as e:
                print(f"  ❌ Error saving to fallback file: {e}")
    else:
        # Overwrite mode or file doesn't exist: save directly
        try:
            synthetic_df.to_csv(OUTPUT_CSV, index=False)
            print(f"✅ Saved {len(synthetic_df)} rows to: {OUTPUT_CSV}")
        except Exception as e:
            print(f"  ❌ Error saving to CSV: {e}")


if __name__ == "__main__":
    main()
