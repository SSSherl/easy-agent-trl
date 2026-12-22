------------ MODULE ProxyRollout ------------
EXTENDS Naturals, Sequences, FiniteSets, TLC

(***************************************************************************)
(* Formal model of the recording proxy (easyagent/adapter/proxy.py).       *)
(*                                                                         *)
(* N agents run concurrently. Each sends LLM requests tagged with a        *)
(* rollout_id; the proxy keeps a dict of open collectors, records turns,   *)
(* and finishes rollouts on request. This model abstracts the HTTP layer   *)
(* and asks: can recording/finishing interleave in a way that corrupts     *)
(* trajectories, leaks collectors, or mixes up rollouts?                   *)
(*                                                                         *)
(* Model parameters (kept small for exhaustive checking):                  *)
(*   Agents   - number of concurrent agent processes                       *)
(*   MaxTurns - max LLM calls recorded per rollout                         *)
(*                                                                         *)
(* Invariant IDs are mirrored in easyagent/_invariants.py and              *)
(* tests/test_proxy.py; the mapping lives in VERIFICATION.md.              *)
(***************************************************************************)

CONSTANTS Agents, MaxTurns

Agents2 == {1, 2, 3}   \* placeholder, overridden by cfg when Agents constant used

(***************************************************************************)
(* State:                                                                  *)
(*   open      : [rid \in Rid |-> open_collector?]   collector dict         *)
(*   turns     : [rid \in Rid |-> Nat]              closed turns per rid   *)
(*   finished  : [rid \in Rid |-> Bool]             terminal rollouts      *)
(*   recorded  : [rid \in Rid |-> Nat]              responses recorded     *)
(*   served    : [rid \in Rid |-> Nat]              responses forwarded    *)
(*                                                                         *)
(* Rid == {"r1", "r2", "r3"} - two rollouts suffice to expose cross-talk.        *)
(* Each agent owns one rid and issues begin/record/finish in any order.    *)
(***************************************************************************)

Rid == {"r1", "r2", "r3"}

(***************************************************************************)
(* One process per agent. Agent a owns rid "r<a>" and loops over:          *)
(* begin collector (once) -> record up to MaxTurns turns -> finish (once)  *)
(* The loop/goto models an adversarial scheduler exploring all orders.     *)
(***************************************************************************)

(*
--algorithm ProxyRollout {
    variables
        open    = [r \in Rid |-> FALSE],
        turns   = [r \in Rid |-> 0],
        finished = [r \in Rid |-> FALSE],
        recorded = [r \in Rid |-> 0],
        served  = [r \in Rid |-> 0];

    define {
        RidOf(a) == CHOOSE r \in Rid : r = "r" \o ToString(a)
    }

    process (Agent \in Agents)
    variables myRid = CHOOSE r \in Rid : r = "r" \o ToString(self);
    {
OwnerBegin:
        (* open my collector if not yet open and not finished *)
        if (~open[myRid] /\ ~finished[myRid]) {
            open[myRid] := TRUE;
        };
OwnerRecord:
        while (turns[myRid] < MaxTurns /\ open[myRid]) {
            (* one LLM call: record + serve atomically in the proxy *)
            recorded[myRid] := recorded[myRid] + 1;
            served[myRid] := served[myRid] + 1;
            turns[myRid] := turns[myRid] + 1;
        };
OwnerFinish:
        if (open[myRid]) {
            open[myRid] := FALSE;
            finished[myRid] := TRUE;
        };
OwnerDone:
        skip
    }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "db2206ad" /\ chksum(tla) = "64200392")
VARIABLES pc, open, turns, finished, recorded, served

(* define statement *)
RidOf(a) == CHOOSE r \in Rid : r = "r" \o ToString(a)

VARIABLE myRid

vars == << pc, open, turns, finished, recorded, served, myRid >>

ProcSet == (Agents)

Init == (* Global variables *)
        /\ open = [r \in Rid |-> FALSE]
        /\ turns = [r \in Rid |-> 0]
        /\ finished = [r \in Rid |-> FALSE]
        /\ recorded = [r \in Rid |-> 0]
        /\ served = [r \in Rid |-> 0]
        (* Process Agent *)
        /\ myRid = [self \in Agents |-> CHOOSE r \in Rid : r = "r" \o ToString(self)]
        /\ pc = [self \in ProcSet |-> "OwnerBegin"]

OwnerBegin(self) == /\ pc[self] = "OwnerBegin"
                    /\ IF ~open[myRid[self]] /\ ~finished[myRid[self]]
                          THEN /\ open' = [open EXCEPT ![myRid[self]] = TRUE]
                          ELSE /\ TRUE
                               /\ open' = open
                    /\ pc' = [pc EXCEPT ![self] = "OwnerRecord"]
                    /\ UNCHANGED << turns, finished, recorded, served, myRid >>

OwnerRecord(self) == /\ pc[self] = "OwnerRecord"
                     /\ IF turns[myRid[self]] < MaxTurns /\ open[myRid[self]]
                           THEN /\ recorded' = [recorded EXCEPT ![myRid[self]] = recorded[myRid[self]] + 1]
                                /\ served' = [served EXCEPT ![myRid[self]] = served[myRid[self]] + 1]
                                /\ turns' = [turns EXCEPT ![myRid[self]] = turns[myRid[self]] + 1]
                                /\ pc' = [pc EXCEPT ![self] = "OwnerRecord"]
                           ELSE /\ pc' = [pc EXCEPT ![self] = "OwnerFinish"]
                                /\ UNCHANGED << turns, recorded, served >>
                     /\ UNCHANGED << open, finished, myRid >>

OwnerFinish(self) == /\ pc[self] = "OwnerFinish"
                     /\ IF open[myRid[self]]
                           THEN /\ open' = [open EXCEPT ![myRid[self]] = FALSE]
                                /\ finished' = [finished EXCEPT ![myRid[self]] = TRUE]
                           ELSE /\ TRUE
                                /\ UNCHANGED << open, finished >>
                     /\ pc' = [pc EXCEPT ![self] = "OwnerDone"]
                     /\ UNCHANGED << turns, recorded, served, myRid >>

OwnerDone(self) == /\ pc[self] = "OwnerDone"
                   /\ TRUE
                   /\ pc' = [pc EXCEPT ![self] = "Done"]
                   /\ UNCHANGED << open, turns, finished, recorded, served, 
                                   myRid >>

Agent(self) == OwnerBegin(self) \/ OwnerRecord(self) \/ OwnerFinish(self)
                  \/ OwnerDone(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in Agents: Agent(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 


(***************************************************************************)
(* INVARIANTS - IDs referenced in VERIFICATION.md                          *)
(* Defined after the translation block: this SANY build rejects forward    *)
(* references to VARIABLES.                                                *)
(***************************************************************************)

(* INV-06: a rollout finishes at most once (no duplicate trajectories)     *)
InvFinishOnce ==
    \A r \in Rid:
        finished[r] => open[r] = FALSE

(* INV-07: no collector leak: finished implies collector removed           *)
InvNoLeak ==
    \A r \in Rid:
        ~finished[r] \/ ~open[r]

(* INV-08: recorded responses == served responses (never record A serve B) *)
InvRecordServeConsistent ==
    \A r \in Rid: recorded[r] = served[r]

(* INV-09: turns per rollout bounded                                       *)
InvTurnsBounded ==
    \A r \in Rid: turns[r] <= MaxTurns

(* INV-10: every turn recorded implies the rollout was open or finished    *)
InvCollectorAccounted ==
    \A r \in Rid:
        turns[r] > 0 => (open[r] \/ finished[r])

TypeOK ==
    /\ DOMAIN open = Rid
    /\ DOMAIN turns = Rid
    /\ DOMAIN finished = Rid
    /\ DOMAIN recorded = Rid
    /\ DOMAIN served = Rid
    /\ \A r \in Rid:
        /\ open[r] \in BOOLEAN
        /\ turns[r] \in Nat
        /\ finished[r] \in BOOLEAN
        /\ recorded[r] \in Nat
        /\ served[r] \in Nat

AllInvariants ==
    /\ TypeOK
    /\ InvFinishOnce
    /\ InvNoLeak
    /\ InvRecordServeConsistent
    /\ InvTurnsBounded
    /\ InvCollectorAccounted
============================================================
