from perturbation_bp.cli import main

# The guard matters: sinter's worker processes re-import the main module.
if __name__ == "__main__":
    main()
