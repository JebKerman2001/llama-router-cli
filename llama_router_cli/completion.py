"""Shell completion script generators."""

import sys


def print_completion(shell: str) -> int:
    if shell == "bash":
        print(
            '_llama_complete() {\n'
            '  local cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '  local prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
            '  local cmds="chat list ls ps pull stop completion"\n'
            '  local flags="--system --no-think --temp --stats --url --version --help"\n'
            '  if [[ "$prev" == "completion" ]]; then\n'
            '    COMPREPLY=($(compgen -W "bash zsh fish" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  if [[ "$cur" == -* ]]; then\n'
            '    COMPREPLY=($(compgen -W "$flags" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  local models\n'
            '  models="$(llama _models 2>/dev/null)"\n'
            '  if [[ "$prev" == "pull" || "$prev" == "stop" || "$prev" == "unload" ]]; then\n'
            '    COMPREPLY=($(compgen -W "$models all" -- "$cur"))\n'
            '    return\n'
            '  fi\n'
            '  COMPREPLY=($(compgen -W "$cmds $models" -- "$cur"))\n'
            '}\n'
            'complete -F _llama_complete llama'
        )
        return 0
    if shell == "zsh":
        print(
            '#compdef llama\n'
            '_llama() {\n'
            '  local -a cmds models\n'
            '  cmds=(chat list ls ps pull stop completion)\n'
            '  models=(${(f)"$(llama _models 2>/dev/null)"})\n'
            '  if (( CURRENT == 2 )); then\n'
            '    _describe "command or model" cmds -- models\n'
            '  elif [[ "${words[2]}" == (pull|stop|unload) ]]; then\n'
            '    _describe "model" models -- "(all)"\n'
            '  elif [[ "${words[2]}" == "completion" ]]; then\n'
            '    compadd bash zsh fish\n'
            '  fi\n'
            '}\n'
            'compdef _llama llama'
        )
        return 0
    if shell == "fish":
        print(
            'complete -c llama -f\n'
            'complete -c llama -n "__fish_use_subcommand" -a "chat list ls ps pull stop completion"\n'
            'complete -c llama -n "__fish_use_subcommand" -a "(llama _models 2>/dev/null)"\n'
            'complete -c llama -n "__fish_seen_subcommand_from pull stop unload" -a "(llama _models 2>/dev/null) all"\n'
            'complete -c llama -n "__fish_seen_subcommand_from completion" -a "bash zsh fish"\n'
            'complete -c llama -s s -l system -d "System prompt"\n'
            'complete -c llama -l no-think -d "Disable thinking traces"\n'
            'complete -c llama -s t -l temp -d "Sampling temperature"\n'
            'complete -c llama -l stats -d "Print token/timing stats"\n'
            'complete -c llama -l url -d "Override llama-server URL"\n'
            'complete -c llama -s v -l version -d "Show version"'
        )
        return 0
    print(f"Unsupported shell '{shell}'. Choose bash, zsh, or fish.", file=sys.stderr)
    return 1
