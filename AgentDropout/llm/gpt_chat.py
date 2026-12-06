import aiohttp
import time
from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt, wait_fixed
from typing import Dict, Any
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI
import async_timeout
from transformers import AutoTokenizer

from AgentDropout.llm.format import Message
from AgentDropout.llm.price import cost_count, cost_count_llama3, cost_count_deepseek, cost_count_usage
from AgentDropout.utils import instrument
from AgentDropout.llm.llm import LLM
from AgentDropout.llm.llm_registry import LLMRegistry


load_dotenv()
# Read from .env (see template.env). load_dotenv() above populates these.
# base_url=None makes the client use the default OpenAI endpoint.
MINE_BASE_URL = os.getenv("BASE_URL") or None
MINE_API_KEYS = os.getenv("API_KEY", "")
# Self-hosted Llama/Qwen server (vLLM). Defaults match the original local setup.
LLAMA_BASE_URL = os.getenv("LLAMA_BASE_URL") or "http://localhost:6789/v1"
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY") or "API-KEY"

# print(MINE_BASE_URL)


# @retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
# async def achat(
#     model: str,
#     msg: List[Dict],):
#     request_url = MINE_BASE_URL
#     authorization_key = MINE_API_KEYS
#     headers = {
#         'Content-Type': 'application/json',
#         'authorization': authorization_key
#     }
#     data = {
#         "name": model,
#         "inputs": {
#             "stream": False,
#             "msg": repr(msg),
#         }
#     }
#     async with aiohttp.ClientSession() as session:
#         async with session.post(request_url, headers=headers ,json=data) as response:
#             response_data = await response.json()
#             if isinstance(response_data['data'],str):
#                 prompt = "".join([item['content'] for item in msg])
#                 cost_count(prompt,response_data['data'],model)
#                 return response_data['data']
#             else:
#                 raise Exception("api error")

@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(model: str, msg: List[Dict],):
    api_kwargs = dict(api_key = MINE_API_KEYS, base_url = MINE_BASE_URL)
    aclient = AsyncOpenAI(**api_kwargs)
    started = time.perf_counter()
    try:
        async with async_timeout.timeout(1000):
            completion = await aclient.chat.completions.create(model=model, messages=msg)
    except Exception as exc:
        instrument.log("call_error", node_id=instrument.CTX_NODE_ID.get(),
                       node_name=instrument.CTX_NODE_NAME.get(), role=instrument.CTX_ROLE.get(),
                       is_decision=instrument.CTX_IS_DEC.get(), model=model,
                       error=repr(exc)[:500],
                       latency_s=round(time.perf_counter() - started, 3))
        raise

    response_message = completion.choices[0].message.content
    if not isinstance(response_message, str):
        # Previously this fell off the end and returned None, which then landed
        # in the next agent's prompt as the literal text "None".
        raise RuntimeError(f"Non-string completion content: {type(response_message)}")

    usage = completion.usage
    cost_count_usage(usage.prompt_tokens, usage.completion_tokens, model)
    instrument.log(
        "calls",
        node_id=instrument.CTX_NODE_ID.get(),
        node_name=instrument.CTX_NODE_NAME.get(),
        role=instrument.CTX_ROLE.get(),
        is_decision=instrument.CTX_IS_DEC.get(),
        model=model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_s=round(time.perf_counter() - started, 3),
        system_prompt=msg[0]["content"] if msg else "",
        user_prompt=msg[-1]["content"] if msg else "",
        response=response_message,
    )
    return response_message

# @retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(6))
async def achat_deepseek(model: str, msg: List[Dict],):
    model = ''
    # print(1111111)
    api_kwargs = dict(api_key = deepseek_api, base_url = deepseek_url)
    aclient = AsyncOpenAI(**api_kwargs)
    try:
        async with async_timeout.timeout(1000):
            completion = await aclient.chat.completions.create(model=model,messages=msg)
        # print(completion)
        response_message = completion.choices[0].message.content
        
        if isinstance(response_message, str):
            prompt = "".join([item['content'] for item in msg])
            cost_count_deepseek(prompt, response_message, model)
            return response_message

    except Exception as e:
        raise RuntimeError(f"Failed to complete the async chat request: {e}")

# Self-hosted Llama (vLLM). Mirrors achat() line for line except the endpoint, so the Llama
# runs are instrumented exactly like the OpenAI runs. The shipped version (a) wrote no
# calls.jsonl row, (b) caught every exception, printed it and returned None -- so tenacity
# never retried and "None" reached the next agent's prompt -- and (c) counted tokens by
# re-tokenizing the joined message text. Now: errors are logged and re-raised (retried),
# non-string content raises, and token counts come from the server's usage field.
@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat_llama(model: str, msg: List[Dict]):
    aclient = AsyncOpenAI(api_key=LLAMA_API_KEY, base_url=LLAMA_BASE_URL)
    started = time.perf_counter()
    try:
        async with async_timeout.timeout(1000):
            completion = await aclient.chat.completions.create(model=model, messages=msg)
    except Exception as exc:
        instrument.log("call_error", node_id=instrument.CTX_NODE_ID.get(),
                       node_name=instrument.CTX_NODE_NAME.get(), role=instrument.CTX_ROLE.get(),
                       is_decision=instrument.CTX_IS_DEC.get(), model=model,
                       error=repr(exc)[:500],
                       latency_s=round(time.perf_counter() - started, 3))
        raise

    response_message = completion.choices[0].message.content
    if not isinstance(response_message, str):
        raise RuntimeError(f"Non-string completion content: {type(response_message)}")

    usage = completion.usage
    cost_count_usage(usage.prompt_tokens, usage.completion_tokens, model)
    instrument.log(
        "calls",
        node_id=instrument.CTX_NODE_ID.get(),
        node_name=instrument.CTX_NODE_NAME.get(),
        role=instrument.CTX_ROLE.get(),
        is_decision=instrument.CTX_IS_DEC.get(),
        model=model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        latency_s=round(time.perf_counter() - started, 3),
        system_prompt=msg[0]["content"] if msg else "",
        user_prompt=msg[-1]["content"] if msg else "",
        response=response_message,
    )
    return response_message


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat(self.model_name,messages)
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass

@LLMRegistry.register('deepseek')
class DeepseekChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat_deepseek(self.model_name,messages)
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass

@LLMRegistry.register('llama')
class LlamaChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name
        # print(11111111111111111111)
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat_llama(self.model_name,messages)
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass