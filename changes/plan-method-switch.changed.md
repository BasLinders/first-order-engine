# an early stop of a fixed or exact plan is held whatever method is used

With an analysis plan whose method is fixed or exact, an analysis before `planned_visitors`
now recommends `continue_collecting_data` for every challenger, also when the call uses another
method (Bayesian, mixture sequential or group-sequential). Before, only a fixed or exact
analysis was held, so a plan stopped early and run with another method could ship. In a null
simulation (3% base rate, 20,000 planned visitors per arm) a Bayesian look at half the sample,
with the planned test run otherwise, shipped 6.1% of experiments against 2.6% when the plan
was followed.

- `stopped_before_plan` is now also raised on a mixture sequential or group-sequential result
  when the plan is fixed, exact or Bayesian and the visitors are fewer than planned.
- The hold covers a harmful challenger too: `stop_and_rollback` from a switched method becomes
  `continue_collecting_data`. The rationale keeps the used method's reading, harm included;
  rolling back stays your decision.
- A Bayesian plan keeps the action of the method used, unless that method is fixed or exact.
- Results without a plan, and results that follow their plan, get the same actions as before.
- `rule_version` is "3".
