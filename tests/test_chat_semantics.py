import subprocess
import sys
import pytest
import os

def test_chat_semantic_flow():
    """
    Tests the chat application's semantic flow by simulating a user conversation.

    This test starts the main chat application, feeds it a series of questions,
    and captures the responses. It checks for the absence of errors in stderr
    and ensures the application exits gracefully.
    """
    questions = [
        "Give me a summary about demographics of the Mental Health Tech survey.",
        "Get me insights about the main differences between man and women regarding mental health help avialability through employer.",
        "Check if the previous insights align with research available online.",
        "Give me overview of number of man and woman by country",
        "What was the conversation about so far?"
    ]

    command = ["uv", "run", "python", "main.py"]
    
    project_root = os.path.dirname(os.path.dirname(__file__))

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=project_root
    )

    def read_until_prompt(prompt="\n> "):
        """Reads from stdout until the specified prompt is encountered."""
        output = ""
        buffer = []
        prompt_chars = list(prompt)

        while True:
            # Check if process has terminated prematurely
            if process.poll() is not None and output == "":
                # if we haven't read anything and the process is dead, something is wrong.
                raise RuntimeError("Process terminated before sending any output.")

            char = process.stdout.read(1)
            if not char:
                break
            
            output += char
            buffer.append(char)

            if len(buffer) > len(prompt_chars):
                buffer.pop(0)

            if buffer == prompt_chars:
                break
        
        return output[:-len(prompt_chars)] if output.endswith(prompt) else output

    # Read the initial welcome message and the first prompt
    initial_output = read_until_prompt()
    print("--- Chatbot Welcome Message ---")
    print(initial_output)
    print("-----------------------------")

    # Iterate through the questions
    for i, question in enumerate(questions):
        # Check if the process is still running before sending the next question
        if process.poll() is not None:
            stdout_remaining = process.stdout.read()
            stderr_output = process.stderr.read()
            pytest.fail(
                f"Chatbot process terminated unexpectedly before question #{i+1} ('{question}').\n"
                f"Return code: {process.returncode}\n"
                f"--- Remaining STDOUT ---\n{stdout_remaining}\n"
                f"--- STDERR ---\n{stderr_output}"
            )

        print(f"\n--- Question {i+1}: {question} ---")
        process.stdin.write(question + '\n')
        process.stdin.flush()

        response = read_until_prompt()
        print(f"--- InsightBot Response {i+1} ---")
        print(response.strip())
        print("---------------------------------")
        assert len(response.strip()) > 0, f"Received empty response for question {i+1}"

    print("\n--- Exiting ---")
    process.stdin.write("exit\n")
    process.stdin.flush()

    try:
        stdout, stderr = process.communicate(timeout=120)
        print("\n--- Final stdout ---")
        print(stdout)
        if stderr:
            print("--- Stderr ---", file=sys.stderr)
            print(stderr, file=sys.stderr)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        pytest.fail(f"Process timed out after 120 seconds. \nStdout: {stdout}\nStderr: {stderr}")

    assert process.returncode == 0, f"Process exited with non-zero return code: {process.returncode}"
    assert "Traceback" not in stderr, "Traceback found in stderr"
    assert "Error" not in stderr, "The word 'Error' found in stderr"
    assert "UnexpectedModelBehavior" not in stdout, "UnexpectedModelBehavior found in stdout"
    assert "I'm sorry, I encountered an issue" not in stdout, "Bot reported an issue in stdout"