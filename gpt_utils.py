# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from PIL import Image
import pandas as pd
import os
import base64
import numpy as np
import re
import io

from tqdm import tqdm
from datetime import datetime
from collections import Counter
import math
import openai
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI


PROMPT_FALSE_POSITIVE = """
Are there markings visible in this image of a piece of wood?
Markings may be symbolic, numeric, text, or a combination. 
There may also be illegible markings. These could be just the edge of a marking that is cutoff at the image boundary or something with very low contrast. If the marking is at all coherent, though, do not reply 'illegible.'
Finally, some images do not have markings. These could be images that are not of wood at all but of something totally irrelevant like a shoe. They may also be malformed images that are totally black or empty. Or they might be images of wood with no markings. 
Reply either 'illegible' for illegible markings, 'empty' for no marking, or 'marking' if there is any marking at all.
If you are unsure, reply 'marking' so that we do not discard relevant markings.
"""

PROMPT_ORIENTATION = """
Which of these four images looks 'right side up' in terms of the text marking on the log.
Reply '1', '2', '3', or '4'.
"""

PROMPT_OCR = """
There is {} in this image. What is written?
There is often text pertaining to weight (a number followed by kg) or length (a number followed by cm). Reply "height/weight" for this and do not provide the full text.
We know that common text patterns include the initials BG, BB, KK, MK, AC, AD, and SD.
Also, the letter 'A' or the initials 'YY' are often followed by numbers (like A4 for example).
Numbers are also common, in which case you should reply with the number, as are single character letters. Provide the full text whenever this is the case. 
If you can't provide text or are very unsure, reply "illegible."
Otherwise, reply with your best guess. Do not do any sort of lead-in like "I think the text is" or "the text appears to be".
Just give the answer.
"""

PROMPT_CHOICE = """
Which of these is a better guess for what is written in this marking? 
{}
Reply only with {}
"""

PROMPT_DESCRIPTION = """
This image contains {}.
Provide a brief description of that marking. Details may include some or all of:
the color of the marking, the thickness of the writing, the style and signature handwriting details of the characters. 
Pay extra attention to any distinctive details of written characters, for example cross-bars, loops, or sharp angle.
An example good response would be:
'BB' written in thick blue ink, the Bs have sharp pointed loops, and the pen strokes are very dark. 
Another example would be: "a sequence of asterisks tightly clustered in a line."
"""

PROMPT_SPLIT = """
Are there two distinct of markings in this image? 
You can be sure that there are two distinct markings if the marking are on separate logs of wood, or if the markings
have clear differences in thickness, color, style, or orientation.
The most common marking is just text, often either numeric or a pair of initials.
Another type of marking has text related to weight or length in the form of a number followed by kg (for weight) or cm (for length).
Another common type is initials (two letters). Another is a series of Xs and/or Os. Another is a number written inside a circle.
Two markings may overlap or be very near each other.
If there are not multiple clearly different markings, reply 'no'. If you cannot determine an answer, reply 'no'.
Otherwise, provide a short description (under 5 words) of each marking separated by commas. The description for any text marking (letters, numbers, or both)
should just be 'text'. This does not apply to text written inside a circle or surrounded by arcs or semi-circles.
"""

PROMPT_SYMBOL_NAME = """
In just a few (<5) words, give a brief descriptive name to the marking shown in this image. It is a marking on a piece of wood.
Some examples of observed markings are: a z in a circle, numbers in a circle, triangles, squares, asterisks. 
If you cannot view the image, reply "illegible." If the marking seems cutoff, incomplete, or too faint to see, reply "illegible."
If the marking has an X, O, or anything that looks like an X (i.e. a cross), reply "X/O"
"""

PROMPT_SYMBOL_NAME_CHOICE = """
An AI agent has come up with a few guesses as to what the symbol in the image is. It's a symbol drawn on wood.
The guesses may include preamble text like "The symbol appears to be __". Ignore that.
The list of guesses may have repetitions. You need to choose the best guess based on the image and then reply with the guess without any preamble.
For example, if the best guess said "The symbol appears to be a black circle," you would reply "black circle."
The guesses are: {}
"""

PROMPT_SYMBOL_OR_TEXT = """
There is a marking on a piece of wood in this image. Is it text or symbolic?

Text means that the marking is composed of letters and/or numbers. Numbers and letters are both very common.
Often the marking will be a single letter or a single number. Initials - pairs of letters - are also very common.

Symbolic means everything else, for example asterisk symbols, squares, lines that don't form english letters, etc.
X and O markings should be considered symbols, not letters, but only when the marking doesn't contain any other letters.

Text (letters, numbers, or a combination) often appears inscribed inside a circle or arc. That is a symbol, not text, because of the circle.
Sometimes, the image will be cutoff and you will just see part of the symbol, which might look like just the top half of the lettering and a semi-circle surrounding it.
This symbol is called "number in circle."

Reply either with 'text' if the marking is text or with a very short (3 words or fewer) name for the symbol.

For example, if the image is of a series of X markings, you should reply "X's". If the image is of the number C125 in a circle, you should reply "number in circle."
If the image is of the letters BB you should reply "text."
"""

PROMPT_DESCRIBE_REPEATED_SYMBOL = """
An AI Agent has determined that there are multiple distinct markings in this image. The different markings are: {}.
The marking described as {} is determined to appear multiple times. Provide a brief description of the style in which the 
{} marking is made. Details may include some or all of:
the color of the marking, the thickness of the writing, the style and signature handwriting details of the characters. 
Pay extra attention to any distinctive details of written characters, for example cross-bars, loops, or sharp angles.
"""

PROMPT_PREFIX_MULTI_DIFFERENT = """
An AI Agent has determined that there are multiple distinct markings in this image. The different markings are: {}.
For the following question, focus ONLY on the {} marking:
"""

OCR_MULTI_PREFIX = """
An AI Agent has determined that there are multiple text markings in this image.
I am about to give you instructions on how to parse the text. Follow them once for each distinct block
of written text, and give the final results in a list separated by commas.
"""


class GPTVisionAgent(object):
    """
    This class wraps around the azure-openAI classes and
    provides easy interfaces for asking questions against images.
    """

    def __init__(self, openai_client, model_name="gpt-4o"):
        """
        Parameters:
        openai_client: object returned by calling AzureOpenAI() with credentials
        model_name (str): valid model name in AzureOpenAI
        """

        self.client = openai_client
        self.model_name = model_name

    def submit_prompt(self, prompt_list):
        """
        Take in a list of tuples, each representing a piece of a prompt, and return the
        response. Each tuple should be of the form (type, message), where type can be either
        text, image, or image_url. If the type is img, then the message can be either the
        Pil.Image object or a path to an image. The image will be converted into a format
        that is readable by the GPT agent.

        For example you can submit a prompt in the form:
        [('text', 'What is in this image?'), ('img', <Image>)]
        """

        content = []
        for sub_list in prompt_list:

            item_type = sub_list[0]
            msg = sub_list[1]

            if item_type == "text":

                content += [{"type": "text", "text": msg}]

            elif item_type in ["image", "image_url"]:

                if type(msg) == str:
                    img_uri = prepare_image_for_gpt(img=None, image_path=msg)
                else:
                    img_uri = prepare_image_for_gpt(img=msg, image_path="")

                content += [{"type": "image_url", "image_url": {"url": img_uri}}]

            else:

                raise ValueError(f"Unknown content type: {item_type}")

        messages = [{"role": "user", "content": content}]
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, max_tokens=400
        )

        return response.choices[0].message.content

    def repeat_prompt(self, prompt_list, n, ignored_responses, strip_responses=True):
        """
        The GPT responses are often improved by asking the same questions repeatedly, and
        then asking the agent to choose the best answer. This function is a wrapper around
        submit_prompt which submits the prompt n times, ignores certain responses that
        represent null answers, and then returns the full list of responses.
        """

        response_list = []
        for i in range(n):
            response = self.submit_prompt(prompt_list)

            if strip_responses:
                response = re.sub("\\.", "", response).strip()

            response_list += [response]

        response_list_clean = [i for i in response_list if i not in ignored_responses]

        if len(response_list_clean) == 0:

            # If there are only the null answers, return any of them
            return list(set(response_list[0]))

        else:

            return list(set(response_list_clean))


def prepare_image_for_gpt(
    img=None,
    image_path: str = "",
    max_size: tuple[int, int] = (256, 256),  # max width, height in pixels
    quality: int = 70,  # JPEG quality: 1–95
) -> str:
    """
    Opens an image, resizes it to fit within max_size,
    compresses as JPEG,and returns a base64 data URI.
    """

    if (not img) and (image_path == ""):
        raise ValueError(
            "Error: both img and image_path are empty. No image to translate."
        )

    elif not img:

        img = Image.open(image_path)

    # Resize in-place, preserving aspect ratio
    img.thumbnail(max_size, Image.LANCZOS)

    # Save to memory buffer with specified quality
    buffer = io.BytesIO()
    save_kwargs = {"format": "JPEG", "quality": quality, "optimize": True}
    # If grayscale, PIL will auto-save as single-channel JPEG
    img.save(buffer, **save_kwargs)

    # Base64-encode
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def full_llm_label(img, GPTAgent):
    """
    Provide "full label" including whether an extraction image is a false positive,
    illegible, or valid. And then if valid, either name the symbol or parse the
    text. And then describe.
    """
    img_class = get_broad_class(img, GPTAgent)

    if img_class == "illegible":
        return [{"label": "illegible"}]
    elif img_class == "false_positive":
        return [{"label": "false_positive"}]

    elif img_class == "marking":

        return label_valid_marking(img, GPTAgent)


def describe_marking(img, GPTAgent, prompt_insert, prompt_base=PROMPT_DESCRIPTION):
    """
    Use the GPTAgent to describe a marking. This is actually quite a generic function if you
    replace the prompt_base.

    Parameters:
    img (Pil.Image): the image file as loaded with Pil.Image.open('file.jpg')
    GPTAgent ()
    """
    if prompt_insert.lower() in ["illegible", "illegible."]:

        prompt_insert = "a vague symbolic or incomplete marking"

    prompt = [("text", prompt_base.format(f"{prompt_insert}")), ("image", img)]

    desc = GPTAgent.submit_prompt(prompt)

    return desc


def parse_text(
    img,
    GPTAgent,
    prompt_insert="text",
    rep=6,
    return_json=False,
    prompt_base=PROMPT_OCR,
    ignored_responses=["illegible"],
):
    """
    A method specifically for parsing text. Submit a pre-written OCR
    prompt, repeat it, and choose the best option.
    """
    prompt = [("text", prompt_base.format(prompt_insert)), ("image", img)]

    # Repeat the OCR prompt rep times
    text_options = GPTAgent.repeat_prompt(
        prompt, n=rep, ignored_responses=ignored_responses
    )

    # If we only have one repeated response, return it
    if len(text_options) == 1:

        text_content = text_options[0]

    else:

        # Otherwise, ask the agent to choose the best response
        choice_prompt = [
            (
                "text",
                PROMPT_CHOICE.format(or_list(text_options), or_list(text_options)),
            ),
            ("image", img),
        ]

        text_content = GPTAgent.submit_prompt(choice_prompt)

    if return_json:

        desc = describe_marking(
            img, GPTAgent, prompt_insert=f"the text {text_content} written on wood"
        )

        # if the text is only X/O, call that an X/O symbol
        if len(re.sub("[XO]", "", text_content.upper())) == 0:
            return {"label": "symbol", "symbol_name": "X/O", "description": desc}
        else:
            return {"label": "text", "text_content": text_content, "description": desc}

    else:
        return text_content


def label_symbol(img, GPTAgent, prompt_base=PROMPT_SYMBOL_NAME):

    prompt = [("text", prompt_base), ("image", img)]

    symbol_name_options = GPTAgent.repeat_prompt(prompt, n=4, ignored_responses=[])

    prompt = [
        ("text", PROMPT_SYMBOL_NAME_CHOICE.format(symbol_name_options)),
        ("image", img),
    ]

    symbol_name = GPTAgent.submit_prompt(prompt)

    return {
        "label": "symbol",
        "symbol_name": symbol_name,
        "description": describe_marking(img, GPTAgent, symbol_name),
    }


def label_valid_marking(img, GPTAgent):

    # Orient the image
    img = orient_for_text(img, GPTAgent)

    # Check to see if there are multiple distinct markings
    has_multiple_markings, marking_labels = check_multiple_markings(img, GPTAgent)

    # If multiple markings, then proceed with separate labeling process
    if has_multiple_markings:
        return label_multiple_markings(img, GPTAgent, marking_labels)

    # Distinguish symbol vs. text
    symbol_vs_text_prompt = [("text", PROMPT_SYMBOL_OR_TEXT), ("image", img)]

    s_or_t = GPTAgent.repeat_prompt(symbol_vs_text_prompt, n=3, ignored_responses=[])

    # The s_or_t response comes from repeat prompt, so can either be a single item (i.e. "text")
    # or a list (i.e. ['text','symbol']). We want to default to text so that we can at least try
    # to parse and match all text. Therefore, if any element of the list matches a keyword that
    # means the marking is text, we proceed to parse text. Otherwise, we label the symbol.

    if type(s_or_t) == list:

        for a in s_or_t:
            if ("text" in a) or ("alphanumeric" in a):
                return [
                    parse_text(
                        img,
                        GPTAgent,
                        prompt_insert="text written on wood",
                        return_json=True,
                    )
                ]

    elif "text" in s_or_t:

        return [
            parse_text(
                img, GPTAgent, prompt_insert="text written on wood", return_json=True
            )
        ]

    return [label_symbol(img, GPTAgent)]


def check_multiple_markings(img, GPTAgent):
    """
    Identify whether or not the image contains multiple distinct markings.
    If not, return False, None. If yes, return True, [list of the short names for the different markings].
    """

    multiple_markings_prompt = [("text", PROMPT_SPLIT), ("image", img)]

    mm_resp = GPTAgent.repeat_prompt(
        multiple_markings_prompt, n=5, ignored_responses=["no", "no.", "No", "No."]
    )

    if mm_resp[0] in ["no", "no.", "No", "No."]:

        return False, None

    mm_resp = [i for i in mm_resp if "," in i]

    if len(mm_resp) == 0:

        return False, None

    elif len(mm_resp) > 1:

        choice_prompt = [
            ("text", PROMPT_CHOICE.format(or_list(mm_resp), or_list(mm_resp))),
            ("image", img),
        ]

        mm_clean = GPTAgent.submit_prompt(choice_prompt)

    else:
        mm_clean = mm_resp[0]

    return True, mm_clean.split(",")


def get_broad_class(img, GPTAgent):
    """
    Determine whether the marking is false positive, illegible, or a valid marking.
    """

    prompt = [("text", PROMPT_FALSE_POSITIVE), ("image", img)]
    fp_or_marking = GPTAgent.submit_prompt(prompt)

    if fp_or_marking == "marking":

        return "marking"

    elif "incomplete" in fp_or_marking:

        return "illegible"

    elif "empty" in first_class:

        return "false_positive"

    else:

        raise ValueError(f"Unknown response: {fp_or_marking}")


def label_multiple_markings(img, GPTAgent, marking_labels):
    """
    The label_multiple_markings process is a tad complicated
    because each marking can be text or symbolic and therefore has
    to be parsed differently.
    """

    label_list = []

    # split out the text and symbolic markings
    text_markings = [i for i in marking_labels if i == "text"]
    symbolic_markings = [i for i in marking_labels if i != "text"]

    # The same symbol may appear multiple times. In this situation, we cannot
    # easily tell the GPT Agent which to describe. Given that they are the same
    # we will provide one description duplicated. This is why we split out the
    # symbols that appear more than once. Note: it is rare to have multiple markigns
    # and extremely rare to have multiple markings of duplicated symbols.
    symbol_cts = dict(Counter(symbolic_markings))
    repeated_symbols = [i for i in symbolic_markings if symbol_cts[i] > 1]
    single_symbols = [i for i in symbolic_markings if symbol_cts[i] == 1]

    if len(text_markings) > 1:
        # Pase the text markings. This is different from parse_text
        # because we are pointing the agent to specific sub-markings
        # to parse

        marking_options = ["text"] + list(symbol_cts.keys())
        prompt = [
            ("text", OCR_MULTI_PREFIX),
            ("text", PROMPT_OCR.format("text on wood")),
            ("image", img),
        ]

        text_content_list = GPTAgent.sumbit_prompt(prompt).split(",")

        for tc in text_content_list:

            desc = describe_marking(
                img, GPTAgent, prompt_insert=f"the text {tc} written on wood"
            )

            label_list += [{"label": "text", "text_content": tc, "description": desc}]

    elif len(text_markings) == 1:

        # Pase the text markings. Here we point the agent to the only
        # text marking

        marking_options = ["text"] + list(symbol_cts.keys())
        text_content = parse_text(
            img,
            GPTAgent,
            prompt_base=PROMPT_PREFIX_MULTI_DIFFERENT.format(marking_options, "text")
            + PROMPT_OCR,
        )

        desc = describe_marking(
            img, GPTAgent, prompt_insert=f"the text {text_content} written on wood"
        )
        label_list += [
            {"label": "text", "text_content": text_content, "description": desc}
        ]

    for short_symbol_name in single_symbols:

        # Label the symbols, pointing to each specifically

        symbol_prompt_extended = (
            PROMPT_PREFIX_MULTI_DIFFERENT.format(marking_options, short_symbol_name)
            + PROMPT_SYMBOL_NAME
        )
        symbol_label = label_symbol(img, GPTAgent, symbol_prompt_extended)

        label_list += [symbol_label]

    for short_symbol_name in repeated_symbols:

        # Label the symbols, pointing to the repeated symbol(s)

        prompt = PROMPT_DESCRIBE_REPEATED_SYMBOL.format(
            marking_options, short_symbol_name, short_symbol_name
        )
        desc = GPTAgent.submit_prompt([("text", prompt), ("image", img)])

        n = symbol_cts[short_symbol_name]

        label_list += [
            {"label": "symbol", "symbol_name": short_symbol_name, "description": desc}
        ] * n

    return label_list


def or_list(l):
    """
    helper function for formatting the prompt designed to choose the best response
    from a list, this method concatenates the list to a string with the word "or"
    between the penultimate and final elements.
    """
    s = ""
    for i in range(len(l) - 1):
        s += l[i]
        s += ", "
    s += "or "
    s += l[len(l) - 1]
    s += "."
    return s


def orient_for_text(img, GPTAgent):
    """
    A method specifically for orienting the image in the way that
    is "right-side-up" relative to the text in the image. First, the image
    is rotated to each of the cardinal directions. Then the 4 images are
    shown to the agent with a prompt designed to choose the correct one.
    """
    img_list = [
        img,
        img.rotate(90, expand=True),
        img.rotate(180),
        img.rotate(270, expand=True),
    ]

    prompt = [("text", PROMPT_ORIENTATION)] + [("image", i) for i in img_list]

    resp_dict = {1: 0, 2: 0, 3: 0, 4: 0}
    for i in range(5):
        resp = GPTAgent.submit_prompt(prompt)
        for j in ["1", "2", "3", "4"]:
            if j in str(resp):
                resp_dict[int(j)] = resp_dict[int(j)] + 1
                break

    orientation_response = GPTAgent.submit_prompt(prompt)

    try:

        orientation_index = max(resp_dict, key=resp_dict.get)

    except:

        orientation_index = 1

    return img_list[orientation_index - 1]


def setup_openai_client(endpoint, api_version):
    """
    Sets up the Azure OpenAI client using managed identity for authentication.

    Returns:
        AzureOpenAI: Configured Azure OpenAI client.
    """
    # Create a token provider using the managed identity
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )

    # Create an Azure OpenAI client with the token provider
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=f"https://{endpoint}.openai.azure.com/",
        azure_ad_token_provider=token_provider,
    )

    return client
