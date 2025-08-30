import logging
from typing import List, Tuple
from pydantic import BaseModel
from ollama import chat
from mythologizer_postgres.connectors import get_random_myth_in_memory_for_myth_forge, insert_myth_writing
import time

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('myth_forge.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

model = "huggingface.co/DavidAU/Llama-3.2-8X3B-MOE-Dark-Champion-Instruct-uncensored-abliterated-18.4B-GGUF:latest"

def forge_story_from_random_myth_in_memory() -> tuple[int, str]:
    logger.info("Starting story forging process")
    n_closest_mythemes = 5
    logger.info(f"Fetching random myth with {n_closest_mythemes} closest mythemes")

    myth_id, mythemes_data, culture_data = get_random_myth_in_memory_for_myth_forge(
        n_closest_mythemes
    )
    
    logger.info(f"Retrieved myth ID: {myth_id}")
    logger.info(f"Found {len(mythemes_data)} mythemes to process")
    logger.info(f"Culture data: {culture_data}")

    reworked_mythemes = []

    for i, mytheme_data in enumerate(mythemes_data, 1):
        sentence, weight, closest_mythmes = mytheme_data
        logger.info(f"Processing mytheme {i}/{len(mythemes_data)}: '{sentence}' (weight: {weight:.5f})")
        
        reworked_mytheme = ollame_rework_mytheme(
            sentence,
            closest_mythmes
        )
        logger.info(f"Reworked mytheme {i}: '{reworked_mytheme}'")
        reworked_mythemes.append((reworked_mytheme, weight))
    
    logger.info(f"All mythemes processed. Generating final story...")
    # Generate the final story from the reworked mythemes
    story = ollame_forge_story(reworked_mythemes, culture_data)
    logger.info(f"Story generation completed. Length: {len(story)} characters")
    return myth_id, story


def ollame_forge_story(mythemes: List[Tuple[str, float]], culture_data: Tuple[str, str]):
    logger.info("Starting story generation with Ollama")
    logger.info(f"Input mythemes: {len(mythemes)} items")
    logger.info(f"Culture data: {culture_data}")
    
    def get_user_prompt():
        return f"""
You are an expert in statistical modeling, cultural analysis, storytelling and mythology.

In a system where myth is modeled as a linear combination of mythemes, I want you to write out the myth that is described by the following mythemes and weights. Write out the myth into a short, poetic style so it feels like an ancient forgotten oral tale. Dont give any names to the characters if there are any.

Only use the mythemes you are given.

Incorporate the culture description you are given into the story. These cultures shaped the myth and the mythemes you are given. Don't overuse it or incorporate it into every sentence. Just slightly sprinkle their traits and values into the story to influence the way the myth is told.

IMPORTANT: Respond with ONLY a valid JSON object containing the story field. Do not include any additional text, explanations, or formatting outside the JSON.

The mythemes: {[f"{mytheme[0]}: {mytheme[1]:.5f}" for mytheme in mythemes]}

The culture description: {[f"{culture[0]}: {culture[1]}" for culture in culture_data]}
"""

    class Story(BaseModel):
        story: str

    system_prompt = "You are an expert in statistical modeling, cultural analysis, storytelling and mythology."
    
    logger.info(f"Using model: {model}")
    logger.info("Sending request to Ollama...")
    
    try:
        response = chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": get_user_prompt()}
            ],
            format=Story.model_json_schema(),
        )
        logger.info("Received response from Ollama")
        logger.debug(f"Raw response content: {response.message.content}")
        
        # Clean the response content to handle potential formatting issues
        content = response.message.content.strip()
        
        # Try to extract JSON if the response has extra formatting
        if content.startswith('{') and content.endswith('}'):
            # Looks like valid JSON
            pass
        elif '{' in content and '}' in content:
            # Extract JSON part
            start = content.find('{')
            end = content.rfind('}') + 1
            content = content[start:end]
            logger.info(f"Extracted JSON from response: {content}")
        
        try:
            story: Story = Story.model_validate_json(content)
            logger.info(f"Successfully parsed story response")
            return story.story
        except Exception as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.error(f"Response content: {content}")
            # Return a fallback story
            return "A tale of ancient wisdom, lost in the mists of time."
        
    except Exception as e:
        logger.error(f"Error in story generation: {str(e)}")
        raise
        

def ollame_rework_mytheme(
        orginal_mytheme_text: str,
        closest_mytheme_samples: List[Tuple[str, float]]
):
    logger.info(f"Reworking mytheme: '{orginal_mytheme_text}'")
    logger.info(f"Found {len(closest_mytheme_samples)} closest mytheme samples")
    
    def get_user_prompt():
        return f"""
You are an expert in statistical modeling, cultural analysis, storytelling and mythology.

In a system where mythmes, the building blocks of myths, are modeled as embeddings, the meaning of the mytheme: "{orginal_mytheme_text}" may have shifted. If this is the case, please rework the mytheme to reflect the new meaning.

To asses this shift in meaning, I will provide you with {len(closest_mytheme_samples)} closest mythemes that are found at the current shifted position in the embedding space together with their distance to this new shifted position.

The mytheme you are given: "{orginal_mytheme_text}"

# give the mytheme sentence together with the distance with 5 digits after the comma
The closest mythemes: {[f"{mytheme[0]}: {mytheme[1]:.5f}" for mytheme in closest_mytheme_samples]}
"""

    class Mytheme(BaseModel):
        mytheme: str

    system_prompt = "You are an expert in statistical modeling, cultural analysis, storytelling and mythology."

    logger.info("Sending mytheme rework request to Ollama...")
    
    try:
        response = chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": get_user_prompt()}
            ],
            format=Mytheme.model_json_schema(),
        )
        logger.info("Received mytheme rework response from Ollama")
        logger.debug(f"Raw mytheme response content: {response.message.content}")
        
        # Clean the response content to handle potential formatting issues
        content = response.message.content.strip()
        
        # Try to extract JSON if the response has extra formatting
        if content.startswith('{') and content.endswith('}'):
            # Looks like valid JSON
            pass
        elif '{' in content and '}' in content:
            # Extract JSON part
            start = content.find('{')
            end = content.rfind('}') + 1
            content = content[start:end]
            logger.info(f"Extracted JSON from mytheme response: {content}")
        
        try:
            mytheme: Mytheme = Mytheme.model_validate_json(content)
            logger.info(f"Successfully parsed mytheme response")
            return mytheme.mytheme
        except Exception as e:
            logger.error(f"Failed to parse mytheme JSON response: {e}")
            logger.error(f"Mytheme response content: {content}")
            # Return the original mytheme as fallback
            return orginal_mytheme_text
        
    except Exception as e:
        logger.error(f"Error in mytheme rework: {str(e)}")
        raise

def post_forged_story_to_database(myth_id: int, story: str):
    logger.info("Posting forged story to database")
    insert_myth_writing(myth_id, story)
    logger.info("Forged story posted to database")


def main():

    wait_seconds_between_forging = 10

    while True:
        myth_id, story = forge_story_from_random_myth_in_memory()
        post_forged_story_to_database(myth_id, story)
        time.sleep(wait_seconds_between_forging)

    

if __name__ == "__main__":
    main()