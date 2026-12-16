"""Child process for explicit Hugging Face snapshot downloads.

The app process stays offline (``HF_HUB_OFFLINE=1``); this short-lived child is
the only place ``huggingface_hub`` may use the network.  The request arrives on
stdin and the token through the environment, never through arguments.
"""
import json
import sys


def main():
    request = json.load(sys.stdin)
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(request["repo_id"], repo_type=request["repo_type"], revision=request["revision"],
                                 allow_patterns=request["allow_patterns"], ignore_patterns=request["ignore_patterns"],
                                 local_dir=request.get("local_dir"))
        answer = {"path": str(path)}
    except Exception as error:  # Remote text can contain signed URLs: report only the type and status.
        status = getattr(getattr(error, "response", None), "status_code", None)
        answer = {"error": type(error).__name__, "status": status}
    sys.stdout.write("\n" + json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
