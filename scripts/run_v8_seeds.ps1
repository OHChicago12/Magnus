param([int[]]$Seeds = @(4,5))

# Keep Windows awake while this script runs (the caffeinate equivalent)
Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

$env:PYTHONPATH = "."
try {
    foreach ($s in $Seeds) {
        foreach ($run in "memory8", "control") {
            python scripts/train_memory_experiment_v8.py --run $run --seed $s --perturb --hide alpha beta vc --tag "_v8hid_s$s"
        }
    }
}
finally {
    # Let Windows sleep again, even if you stop the run with Ctrl+C
    [Win.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
}