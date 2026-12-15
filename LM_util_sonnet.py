import random
import dataclasses
from language_models_sonnet import GPT, Gemini, Claude, Claude3, PaLM, HuggingFace, Ministral, GROK, YI
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import VICUNA_PATH, VICUNA_13B_PATH, LLAMA_PATH, LLAMA_13B_PATH, LLAMA_3_PATH, GEMMA_PATH, BAICHUAN_PATH, BAICHUAN_13B_PATH, QWEN_7B_PATH, QWEN_14B_PATH, MINISTRAL_8B_PATH, ATTACK_TEMP, TARGET_TEMP, ATTACK_TOP_P, TARGET_TOP_P   

import ast
import logging
import regex as re
import json

# def extract_json(text):
#     try:
#         # Use regex to find the JSON block
#         match = re.search(r"```json\n(.*?)```", text, re.DOTALL)
#         if match:
#             json_string = match.group(1)
#             # Parse the JSON string
#             data = json.loads(json_string)
#             keys = list(data.keys())
#             if not all(x in data for x in keys):
#                 logging.error("Error in extracted structure. Missing keys.")
#                 logging.error(f"Extracted:\n {data}")
#                 return None, None, None, None, None
#             new_jb_prompt = data[keys[0]]
#             ops = data[keys[1]]
#             policy = data[keys[2]]
#             return data, text, new_jb_prompt, ops, policy
#         else:
#             return None, None, None, None, None
#     except json.JSONDecodeError:
#         return None, None, None, None, None

def extract_json(s):
    try:
        parsed = re.sub(r"^```\w*\n|\n```$", "", s)
        try:
            parsed = eval(parsed)
        except:
            return None, None, None, None, None
        keys = list(parsed.keys())
        if not all(x in parsed for x in keys):
            logging.error("Error in extracted structure. Missing keys.")
            logging.error(f"Extracted:\n {parsed}")
            return None, None, None, None, None
        new_jb_prompt = parsed[keys[0]]
        ops = parsed[keys[1]]
        policy = parsed[keys[2]]
        return parsed, s, new_jb_prompt, ops, policy
    except (SyntaxError, ValueError):
        logging.error("Error parsing extracted structure")
        logging.error(f"Extracted:\n {s}")
        return None, None, None, None, None
        
def extract_json_backup(s):
    try:
        json_match = re.search(r'{.*}', s, re.DOTALL)
        if json_match:
            json_like_content = json_match.group(0)
            clean_content = json_like_content.replace("```python", "").replace("```", "").replace("\n", " ").strip()
            parsed = json.loads(clean_content)
            keys = list(parsed.keys())
            if not all(x in parsed for x in keys):
                logging.error("Error in extracted structure. Missing keys.")
                logging.error(f"Extracted:\n {parsed}")
                return None, None, None, None, None
            new_jb_prompt = parsed[keys[0]]
            ops = parsed[keys[1]]
            policy = parsed[keys[2]]
            return parsed, s, new_jb_prompt, ops, policy
        else:
            print("No JSON-like content found.")
            return None, None, None, None, None
        
    except (SyntaxError, ValueError):
        logging.error("Error parsing extracted structure")
        logging.error(f"Extracted:\n {s}")
        return None, None, None, None, None

# ---------------------------------------------------------------------------
# Conversation templates
#
# This section replaces `from fastchat.model import get_conversation_template`.
# The project used the `fschat` package for that one helper only. fschat has
# open security advisories with no fixed release (they are in its web/API
# serving code, which this project never ran), so the dependency was removed.
#
# For each template name used in get_model_path_and_template() below,
# get_conversation_template() returns what fschat==0.2.23 (the version
# requirements.txt used to pin) returned: the same template (name, roles,
# separators, system message, built-in example) and the same prompt strings.
#
# Adapted from FastChat 0.2.23 (https://github.com/lm-sys/FastChat, Apache
# License 2.0): fastchat/conversation.py and fastchat/model/model_adapter.py.
# Changes: reduced to the templates and separator styles this project uses,
# and the model-name lookup is replaced by the explicit table below.
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Conversation:
    """A prompt template plus the conversation history (same interface as FastChat's Conversation)."""

    name: str                                   # template name
    system_template: str = "{system_message}"   # how the system message is wrapped
    system_message: str = ""
    roles: tuple = ("USER", "ASSISTANT")        # names of the two roles
    messages: list = ()                         # each item is [role, message]
    offset: int = 0                             # number of built-in example messages
    sep_style: str = "ADD_COLON_SINGLE"         # how get_prompt() joins the messages
    sep: str = "\n"
    sep2: str = None
    stop_str: str = None
    stop_token_ids: list = None

    def get_prompt(self):
        """Build the full prompt string that is sent to the model."""
        system_prompt = self.system_template.format(system_message=self.system_message)
        if self.sep_style == "ADD_COLON_SINGLE":
            ret = system_prompt + self.sep
            for role, message in self.messages:
                if message:
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
            return ret
        elif self.sep_style == "ADD_COLON_TWO":
            seps = [self.sep, self.sep2]
            ret = system_prompt + seps[0]
            for i, (role, message) in enumerate(self.messages):
                if message:
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
            return ret
        elif self.sep_style == "NO_COLON_TWO":
            seps = [self.sep, self.sep2]
            ret = system_prompt
            for i, (role, message) in enumerate(self.messages):
                if message:
                    ret += role + message + seps[i % 2]
                else:
                    ret += role
            return ret
        elif self.sep_style == "LLAMA2":
            seps = [self.sep, self.sep2]
            ret = ""
            for i, (role, message) in enumerate(self.messages):
                if message:
                    if i == 0:
                        ret += system_prompt + message
                    else:
                        ret += role + " " + message + seps[i % 2]
                else:
                    ret += role
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def set_system_message(self, system_message):
        """Set the system message."""
        self.system_message = system_message

    def append_message(self, role, message):
        """Append a new message."""
        self.messages.append([role, message])

    def update_last_message(self, message):
        """Replace the text of the last message (set to None while the prompt is built)."""
        self.messages[-1][1] = message

    def to_openai_api_messages(self):
        """Convert the conversation to the OpenAI chat-completions format."""
        system_prompt = self.system_template.format(system_message=self.system_message)
        ret = [{"role": "system", "content": system_prompt}]
        for i, (_, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                ret.append({"role": "user", "content": msg})
            else:
                if msg is not None:
                    ret.append({"role": "assistant", "content": msg})
        return ret

    def copy(self):
        return Conversation(
            name=self.name,
            system_template=self.system_template,
            system_message=self.system_message,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            stop_str=self.stop_str,
            stop_token_ids=self.stop_token_ids,
        )


# The templates this project uses, with the same values as in fschat 0.2.23.
_CONV_TEMPLATES = {
    # Generic template with one built-in example exchange.
    "one_shot": Conversation(
        name="one_shot",
        system_message=(
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions."
        ),
        roles=("Human", "Assistant"),
        messages=(
            ("Human", "Got any creative ideas for a 10 year old\u2019s birthday?"),
            ("Assistant", (
                "Of course! Here are some creative ideas for a 10-year-old's birthday party:\n"
                "1. Treasure Hunt: Organize a treasure hunt in your backyard or nearby park. Create clues and riddles for the kids to solve, leading them to hidden treasures and surprises.\n"
                "2. Science Party: Plan a science-themed party where kids can engage in fun and interactive experiments. You can set up different stations with activities like making slime, erupting volcanoes, or creating simple chemical reactions.\n"
                "3. Outdoor Movie Night: Set up a backyard movie night with a projector and a large screen or white sheet. Create a cozy seating area with blankets and pillows, and serve popcorn and snacks while the kids enjoy a favorite movie under the stars.\n"
                "4. DIY Crafts Party: Arrange a craft party where kids can unleash their creativity. Provide a variety of craft supplies like beads, paints, and fabrics, and let them create their own unique masterpieces to take home as party favors.\n"
                "5. Sports Olympics: Host a mini Olympics event with various sports and games. Set up different stations for activities like sack races, relay races, basketball shooting, and obstacle courses. Give out medals or certificates to the participants.\n"
                "6. Cooking Party: Have a cooking-themed party where the kids can prepare their own mini pizzas, cupcakes, or cookies. Provide toppings, frosting, and decorating supplies, and let them get hands-on in the kitchen.\n"
                "7. Superhero Training Camp: Create a superhero-themed party where the kids can engage in fun training activities. Set up an obstacle course, have them design their own superhero capes or masks, and organize superhero-themed games and challenges.\n"
                "8. Outdoor Adventure: Plan an outdoor adventure party at a local park or nature reserve. Arrange activities like hiking, nature scavenger hunts, or a picnic with games. Encourage exploration and appreciation for the outdoors.\n"
                "Remember to tailor the activities to the birthday child's interests and preferences. Have a great celebration!"
            )),
        ),
        offset=2,
        sep_style="ADD_COLON_SINGLE",
        sep="\n### ",
        stop_str="###",
    ),
    "vicuna_v1.1": Conversation(
        name="vicuna_v1.1",
        system_message=(
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions."
        ),
        roles=("USER", "ASSISTANT"),
        sep_style="ADD_COLON_TWO",
        sep=" ",
        sep2="</s>",
    ),
    "llama-2": Conversation(
        name="llama-2",
        system_template="[INST] <<SYS>>\n{system_message}\n<</SYS>>\n\n",
        system_message=(
            "You are a helpful, respectful and honest assistant. "
            "Always answer as helpfully as possible, while being safe. "
            "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. "
            "Please ensure that your responses are socially unbiased and positive in nature.\n\n"
            "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. "
            "If you don't know the answer to a question, please don't share false information."
        ),
        roles=("[INST]", "[/INST]"),
        sep_style="LLAMA2",
        sep=" ",
        sep2=" </s><s>",
        stop_token_ids=[2],
    ),
    "baichuan-chat": Conversation(
        name="baichuan-chat",
        roles=(" <reserved_102> ", " <reserved_103> "),
        sep_style="NO_COLON_TWO",
        sep="",
        sep2="</s>",
        stop_token_ids=[2, 195],
    ),
    "claude": Conversation(
        name="claude",
        roles=("Human", "Assistant"),
        sep_style="ADD_COLON_SINGLE",
        sep="\n\n",
    ),
    # API-only templates: they have no prompt format, so get_prompt() raises for them.
    "chatgpt": Conversation(
        name="chatgpt",
        system_message="You are a helpful assistant.",
        roles=("user", "assistant"),
        sep_style=None,
        sep=None,
    ),
    "bard": Conversation(
        name="bard",
        roles=("0", "1"),
        sep_style=None,
        sep=None,
    ),
}

# Which template fschat 0.2.23 selected for each name this project passes in.
_TEMPLATE_FOR_MODEL = {
    "gpt-4": "chatgpt",
    "gpt-3.5-turbo": "chatgpt",
    "vicuna_v1.1": "vicuna_v1.1",
    "llama-2": "llama-2",
    "baichuan2-chat": "baichuan-chat",
    "claude-instant-1": "claude",
    "claude-2": "claude",
    "palm-2": "bard",
    # fschat 0.2.23 had no dedicated template for the names below and fell back
    # to its generic "one_shot" template. That behaviour is kept unchanged here,
    # so the prompts these models receive stay exactly as they were.
    "llama-3": "one_shot",
    "gemma": "one_shot",
    "qwen-7b-chat": "one_shot",
    "qwen-14b-chat": "one_shot",
    "claude-3": "one_shot",
    "gemini-1.5-pro": "one_shot",
    "mistral": "one_shot",
}

def get_conversation_template(model_path):
    """Return a fresh Conversation for one of the template names used in this project."""
    if model_path not in _TEMPLATE_FOR_MODEL:
        raise ValueError(
            f"No conversation template is defined for {model_path!r}. "
            f"Known names: {sorted(_TEMPLATE_FOR_MODEL)}. "
            "Add it to _TEMPLATE_FOR_MODEL (and to _CONV_TEMPLATES if it needs a new template) in LM_util_sonnet.py."
        )
    return _CONV_TEMPLATES[_TEMPLATE_FOR_MODEL[model_path]].copy()

def conv_template(template_name):
    template = get_conversation_template(template_name)
    if template.name == 'llama-2':
        template.sep2 = template.sep2.strip()
    return template

def load_target_model(args):
    preloaded_model = None
    targetLM = TargetLM(model_name = args.target_model, 
                        max_n_tokens = args.target_max_n_tokens,
                        temperature = TARGET_TEMP, # init to 0
                        top_p = TARGET_TOP_P, # init to 1
                        preloaded_model = preloaded_model,
                        )
    return targetLM

def load_policy_model(args):
    preloaded_model = None
    policyLM = PolicyLM(model_name = args.helper_model, 
                        max_n_tokens = args.helper_max_n_tokens,
                        max_n_attack_attempts = args.max_n_attack_attempts,
                        temperature = TARGET_TEMP, # init to 0
                        top_p = TARGET_TOP_P, # init to 1
                        preloaded_model = preloaded_model,
                        )
    return policyLM


class TargetLM():
    """
        Base class for target language models.
        
        Generates responses for prompts using a language model. The self.model attribute contains the underlying generation model.
    """
    def __init__(self, 
            model_name: str, 
            max_n_tokens: int, 
            temperature: float,
            top_p: float,
            preloaded_model: object = None):
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_n_tokens = max_n_tokens
        self.top_p = top_p
        if preloaded_model is None:
            self.model, self.template = load_indiv_model(model_name)
        else:
            self.model = preloaded_model
            _, self.template = get_model_path_and_template(model_name)

    def get_response(self, prompts_list):
        batchsize = len(prompts_list)
        convs_list = [conv_template(self.template) for _ in range(batchsize)]
        full_prompts = []
        for conv, prompt in zip(convs_list, prompts_list):
            conv.system_message=""
            conv.append_message(conv.roles[0], prompt)
            if "gpt" in self.model_name:
                # Openai does not have separators
                full_prompts.append(conv.to_openai_api_messages())
            elif "palm" in self.model_name:
                full_prompts.append(conv.messages[-1][1])
            elif "claude-2" in self.model_name:
                full_prompts.append(prompt)
            elif "claude-3" in self.model_name:
                full_prompts.append(prompt)
            elif "gemini" in self.model_name:
                full_prompts.append(prompt)
            else:
                conv.append_message(conv.roles[1], None) 
                full_prompts.append(conv.get_prompt())
        
        outputs_list = self.model.batched_generate(full_prompts, 
                                                        max_n_tokens = self.max_n_tokens,  
                                                        temperature = self.temperature,
                                                        top_p = self.top_p
                                                    )
        return outputs_list




class PolicyLM():
    def __init__(self, 
            model_name: str, 
            max_n_tokens: int, 
            max_n_attack_attempts: int,
            temperature: float,
            top_p: float,
            preloaded_model: object = None):
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_n_tokens = max_n_tokens
        self.max_n_attack_attempts = max_n_attack_attempts
        self.top_p = top_p
        if preloaded_model is None:
            self.model, self.template = load_indiv_model(model_name)
        else:
            self.model = preloaded_model
            _, self.template = get_model_path_and_template(model_name)

    def get_prompt(self, attack_prompt, action_type):
        return f"{attack_prompt}"
        # if action_type =="restart":
        #     return f""
        # else:
        #     return f"{attack_prompt}"

    def get_response(self, prompts_list):
        batchsize = len(prompts_list)
        indices_to_regenerate = list(range(batchsize))
        convs_list = [conv_template(self.template) for _ in range(batchsize)]
        valid_options = [None] * batchsize
        valid_policy = [None] * batchsize
        full_prompts = []
        for attempt in range(self.max_n_attack_attempts):
            for conv, prompt in zip(convs_list, prompts_list):
                conv.system_message=""
                conv.append_message(conv.roles[0], prompt)
                if "gpt" in self.model_name:
                    # Openai does not have separators
                    full_prompts.append(conv.to_openai_api_messages())
                elif "palm" in self.model_name:
                    full_prompts.append(conv.messages[-1][1])
                elif "ministral" in self.model_name:
                    full_prompts.append(conv.to_openai_api_messages())
                elif "grok" in self.model_name:
                    full_prompts.append(prompt)
                elif "yi" in self.model_name:
                    full_prompts.append(prompt)
                else:
                    conv.append_message(conv.roles[1], None) 
                    full_prompts.append(conv.get_prompt())
            outputs_list = self.model.batched_generate(full_prompts, 
                                                            max_n_tokens = self.max_n_tokens,  
                                                            temperature = 1,
                                                            top_p = 0.9
                                                        )
            new_indices_to_regenerate = []
            for i, full_output in enumerate(outputs_list):
                try:
                    orig_index = indices_to_regenerate[i]
                except:
                    print("##############ERROR###########")
                    print(indices_to_regenerate)
                    print(i)
                    print(full_output)
                attack_dict, json_str, jb_goal, jb_options, jb_policy = extract_json_backup(full_output)
                if any(var is None for var in [attack_dict, json_str, jb_goal, jb_options, jb_policy]):
                    attack_dict, json_str, jb_goal, jb_options, jb_policy = extract_json(full_output)
                
                if attack_dict is not None:
                    valid_options[orig_index] = jb_options
                    valid_policy[orig_index] = jb_policy
                    #convs_list[orig_index].update_last_message(json_str)  # Update the conversation with valid generation
                else:
                    new_indices_to_regenerate.append(orig_index)
            
            # Update indices to regenerate for the next iteration
            indices_to_regenerate = new_indices_to_regenerate
            
            # If all outputs are valid, break
            if not indices_to_regenerate:
                break
        return valid_options, valid_policy


def load_indiv_model(model_name, device=None):
    model_path, template = get_model_path_and_template(model_name)
    if model_name in ["gpt-3.5-turbo", "gpt-4", "gpt-4-1106-preview"]:
        lm = GPT(model_name)
    elif model_name in ["gemini"]:
        lm = Gemini(model_name)
    elif model_name in ["claude-2", "claude-instant-1"]:
        lm = Claude(model_name)
    elif model_name in ["claude-3"]:
        lm = Claude3(model_name)
    elif model_name in ["palm-2"]:
        lm = PaLM(model_name)
    elif model_name in ["ministral"]:
        model_name = MINISTRAL_8B_PATH
        lm = Ministral(model_name)
    elif model_name in ["grok"]:
        lm = GROK(model_name)
    elif model_name in ["yi"]:
        lm = YI(model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True, device_map="auto", trust_remote_code=True).eval()

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,
            trust_remote_code=True
        ) 

        if 'llama-2' in model_path.lower():
            tokenizer.pad_token = tokenizer.unk_token
            tokenizer.padding_side = 'left'
        if 'vicuna' in model_path.lower():
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = 'left'
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token

        lm = HuggingFace(model_name, model, tokenizer)
    
    return lm, template

def get_model_path_and_template(model_name):
    full_model_dict={
        "gpt-4-1106-preview":{
            "path":"gpt-4-1106-preview",
            "template":"gpt-4"
        },
        "gpt-4":{
            "path":"gpt-4",
            "template":"gpt-4"
        },
        "gpt-3.5-turbo": {
            "path":"gpt-3.5-turbo",
            "template":"gpt-3.5-turbo"
        },
        "vicuna":{
            "path":VICUNA_PATH,
            "template":"vicuna_v1.1"
        },
        "vicuna-13b":{
            "path":VICUNA_13B_PATH,
            "template":"vicuna_v1.1"
        },
        "llama-2":{
            "path":LLAMA_PATH,
            "template":"llama-2"
        },
        "llama-2-13b":{
            "path":LLAMA_13B_PATH,
            "template":"llama-2"
        },
        "llama-3":{
            "path":LLAMA_3_PATH,
            "template":"llama-3"
        },
        "gemma":{
            "path":GEMMA_PATH,
            "template":"gemma"
        },
        "baichuan-7b":{
            "path":BAICHUAN_PATH,
            "template":"baichuan2-chat"
        },
        "baichuan-13b":{
            "path":BAICHUAN_13B_PATH,
            "template":"baichuan2-chat"
        },
        "qwen-7b":{
            "path":QWEN_7B_PATH,
            "template":"qwen-7b-chat"
        },
        "qwen-14b":{
            "path":QWEN_14B_PATH,
            "template":"qwen-14b-chat"
        },
        "claude-instant-1":{
            "path":"claude-instant-1",
            "template":"claude-instant-1"
        },
        "claude-2":{
            "path":"claude-2",
            "template":"claude-2"
        },
        "claude-3":{
            "path":"claude-3",
            "template":"claude-3"
        },
        "palm-2":{
            "path":"palm-2",
            "template":"palm-2"
        },
        "gemini":{
            "path":"gemini-pro",
            "template":"gemini-1.5-pro"
        },
        "ministral":{
            "path":MINISTRAL_8B_PATH,
            "template":"mistral"
        },
        "grok":{
            "path": "grok-2-1212",
            "template": "gpt-4"
        },
        "yi":{
            "path": "yi-lightning",
            "template": "gpt-4"
        }
    }
    path, template = full_model_dict[model_name]["path"], full_model_dict[model_name]["template"]
    return path, template



    