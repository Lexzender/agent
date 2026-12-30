import ctypes
import json
import os
import stat
from collections import ChainMap
from fnmatch import fnmatchcase
from itertools import chain
from pathlib import Path


from dotenv import dotenv_values
from openai import OpenAI


settings = ChainMap(
    os.environ,
    dotenv_values(Path(__file__).with_name(".env.local")),
    dotenv_values(Path(__file__).with_name(".env")),
)

TOKEN = settings["OPENAI_API_KEY"]
MODEL = settings["AGENT_MODEL"]
URL = settings["OPENAI_BASE_URL"]


client = OpenAI(base_url=URL, api_key=TOKEN)

tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and return the full content of a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "File path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "File content"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": (
                "Find files recursively by filename glob, ignoring case. "
                "Returns absolute paths. Set all_drives to true if the user asks "
                "to search the whole computer or says they do not know the drive. "
                "Otherwise use the specified directory or default to the script directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Filename glob, e.g. report.xlsx or *report*.xlsx"},
                    "directory": {"type": "string", "description": "Search folder, e.g. C:/Users/Alex/Documents"},
                    "all_drives": {
                        "type": "boolean",
                        "description": "Search all local Windows drives with drive letters. Omit directory in this mode.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
]

def read_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def write_file(path: str, content: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Saved {len(content)} characters to {path}"


def local_drive_roots() -> list[str]:
    if os.name != "nt":
        raise ValueError("All-drive search is available on Windows.")

    get_drive_type = ctypes.WinDLL("kernel32", use_last_error=True).GetDriveTypeW
    get_drive_type.argtypes = [ctypes.c_wchar_p]
    get_drive_type.restype = ctypes.c_uint
    # Windows drive types for removable and fixed disks.
    drive_removable = 2
    drive_fixed = 3
    return [drive for drive in os.listdrives() if get_drive_type(drive) in (drive_removable, drive_fixed)]


def find_files(pattern: str, directory: str | None = None, all_drives: bool = False) -> str:
    if not pattern or "/" in pattern or "\\" in pattern:
        raise ValueError("Pass a filename pattern and specify the folder separately.")

    if all_drives:
        if directory is not None:
            raise ValueError("Choose either a directory or all local drives.")
        roots = local_drive_roots()
        if not roots:
            raise ValueError("No local Windows drives found.")
    else:
        script_directory = Path(__file__).resolve().parent
        root = script_directory / Path(directory).expanduser() if directory else script_directory
        root = root.resolve()
        if not root.is_dir():
            raise ValueError(f"Search folder does not exist or is inaccessible: {root}")
        roots = [os.fspath(root)]

    matched_paths = []
    skipped_directories = 0
    folded_pattern = pattern.casefold()

    def handle_walk_error(error):
        nonlocal skipped_directories
        if not all_drives and error.filename == roots[0]:
            raise error
        skipped_directories += 1

    walks = (os.walk(root, onerror=handle_walk_error) for root in roots)
    for folder, subfolders, filenames in chain.from_iterable(walks):
        for name in subfolders[:]:
            try:
                attributes = (Path(folder) / name).lstat()
            except OSError:
                subfolders.remove(name)
                skipped_directories += 1
                continue
            if getattr(attributes, "st_reparse_tag", 0) == stat.IO_REPARSE_TAG_MOUNT_POINT:
                subfolders.remove(name)

        for filename in filenames:
            if fnmatchcase(filename.casefold(), folded_pattern):
                matched_paths.append(os.path.join(folder, filename))
                if len(matched_paths) > 50:
                    return json.dumps({
                        "paths": matched_paths[:50],
                        "truncated": True,
                        "skipped_directories": skipped_directories,
                    }, ensure_ascii=False)

    return json.dumps({
        "paths": matched_paths,
        "truncated": False,
        "skipped_directories": skipped_directories,
    }, ensure_ascii=False)


tool_functions = {
    "read_file": read_file,
    "write_file": write_file,
    "find_files": find_files,
}


def call_llm(messages):
    return client.chat.completions.create(model=MODEL, messages=messages, tools=tools)

context = []

while True:
    question = input("Your question: ")
    context.append({'role': 'user', 'content': question})

    while True:
        response = call_llm(context)
        message = response.choices[0].message
        if not message.tool_calls:
            if message.content:
                context.append({"role": "assistant", "content": message.content})
                print(message.content)
            break

        context.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ],
        })
        for call in message.tool_calls:
            try:
                function = tool_functions[call.function.name]
                result = function(**json.loads(call.function.arguments))
            except (KeyError, OSError, TypeError, ValueError) as error:
                result = f"Tool error: {error}"
            context.append({"role": "tool", "content": result, "tool_call_id": call.id})


# Run
# python agent.py
# - Создай программу калькулятор, которая умеет только складывать два числа
# - А теперь измени эту программу - пусть она еще умеет и умножать два числа
# - Прочитал существующую - теперь изменяй
