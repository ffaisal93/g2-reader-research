"""Isolated stock vLLM launcher; input alignment uses a separate Gemma template."""
if __name__=='__main__':
    from vllm.entrypoints.cli.main import main
    main()
