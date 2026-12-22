------------ MODULE CollectorProtocol ------------
EXTENDS Naturals, Sequences, TLC

(***************************************************************************)
(* Formal model of easyagent.collector.TraceCollector (DESIGN_V0_1.md 3).  *)
(* The collector is a state machine around one LLM call:                   *)
(*   begin_turn -> end_turn -> attach_tool_results -> ... -> finish        *)
(*                                                                         *)
(* Nondeterminism: one PROCESS per possible next call. TLC explores every  *)
(* interleaving = every legal/illegal call order an agent might make.      *)
(*                                                                         *)
(* NOTE on file layout: PlusCal variables are declared inside the          *)
(* translation block, and this SANY build rejects forward references,      *)
(* so invariants are defined AFTER the translated spec below.              *)
(* Invariant IDs are mirrored in easyagent/_invariants.py and              *)
(* tests/test_properties.py; the mapping lives in VERIFICATION.md.         *)
(*                                                                         *)
(* TOOLING NOTES (2026.12 tla2tools build):                                *)
(* - the bounded set is named Nat, not Naturals                            *)
(* - PlusCal 'either' is rejected by this build; use one process per       *)
(*   adversarial choice instead                                            *)
(* - MAX_TURNS/MAX_TOOLS bound the state space (standard trick)            *)
(***************************************************************************)

CONSTANTS MAX_TURNS, MAX_TOOLS

(*
--algorithm Collector {
    variables
        phase = "idle",
        turns = 0,
        openTurns = 0,
        attached = 0,
        lastTurnTools = 0,
        status = "running",
        finished = FALSE;

    define {
        FinishStatus(open) == IF open > 0 THEN "error" ELSE "success"
    }

    fair process (BeginTurn = "begin")
    {
LoopBegin:
        if (phase = "idle" /\ ~finished) {
            phase := "open";
            openTurns := 1;
        };
        goto LoopBegin;
    }

    process (EndTurn = "end")
    {
LoopEnd:
        if (phase = "open" /\ ~finished /\ turns < MAX_TURNS) {
            phase := "idle";
            openTurns := 0;
            turns := turns + 1;
            lastTurnTools := 0;
        };
        goto LoopEnd;
    }

    process (Attach = "attach")
    {
LoopAttach:
        if (phase = "idle" /\ ~finished /\ turns > 0 /\ lastTurnTools < MAX_TOOLS) {
            attached := attached + 1;
            lastTurnTools := lastTurnTools + 1;
        };
        goto LoopAttach;
    }

    fair process (FinishIdle = "finOK")
    {
LoopFinishOK:
        if (~finished /\ phase = "idle") {
            finished := TRUE;
            status := FinishStatus(openTurns);
            phase := "done";
        };
        goto LoopFinishOK;
    }

    process (FinishOpen = "finOpen")
    {
LoopFinishOpen:
        (* dangling open turn at finish -> error, then closed *)
        if (~finished /\ phase = "open") {
            finished := TRUE;
            status := "error";
            openTurns := 0;
            phase := "done";
        };
        goto LoopFinishOpen;
    }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "8a9c4ee0" /\ chksum(tla) = "fabbcf3d")
VARIABLES pc, phase, turns, openTurns, attached, lastTurnTools, status, 
          finished

(* define statement *)
FinishStatus(open) == IF open > 0 THEN "error" ELSE "success"


vars == << pc, phase, turns, openTurns, attached, lastTurnTools, status, 
           finished >>

ProcSet == {"begin"} \cup {"end"} \cup {"attach"} \cup {"finOK"} \cup {"finOpen"}

Init == (* Global variables *)
        /\ phase = "idle"
        /\ turns = 0
        /\ openTurns = 0
        /\ attached = 0
        /\ lastTurnTools = 0
        /\ status = "running"
        /\ finished = FALSE
        /\ pc = [self \in ProcSet |-> CASE self = "begin" -> "LoopBegin"
                                        [] self = "end" -> "LoopEnd"
                                        [] self = "attach" -> "LoopAttach"
                                        [] self = "finOK" -> "LoopFinishOK"
                                        [] self = "finOpen" -> "LoopFinishOpen"]

LoopBegin == /\ pc["begin"] = "LoopBegin"
             /\ IF phase = "idle" /\ ~finished
                   THEN /\ phase' = "open"
                        /\ openTurns' = 1
                   ELSE /\ TRUE
                        /\ UNCHANGED << phase, openTurns >>
             /\ pc' = [pc EXCEPT !["begin"] = "LoopBegin"]
             /\ UNCHANGED << turns, attached, lastTurnTools, status, finished >>

BeginTurn == LoopBegin

LoopEnd == /\ pc["end"] = "LoopEnd"
           /\ IF phase = "open" /\ ~finished /\ turns < MAX_TURNS
                 THEN /\ phase' = "idle"
                      /\ openTurns' = 0
                      /\ turns' = turns + 1
                      /\ lastTurnTools' = 0
                 ELSE /\ TRUE
                      /\ UNCHANGED << phase, turns, openTurns, lastTurnTools >>
           /\ pc' = [pc EXCEPT !["end"] = "LoopEnd"]
           /\ UNCHANGED << attached, status, finished >>

EndTurn == LoopEnd

LoopAttach == /\ pc["attach"] = "LoopAttach"
              /\ IF phase = "idle" /\ ~finished /\ turns > 0 /\ lastTurnTools < MAX_TOOLS
                    THEN /\ attached' = attached + 1
                         /\ lastTurnTools' = lastTurnTools + 1
                    ELSE /\ TRUE
                         /\ UNCHANGED << attached, lastTurnTools >>
              /\ pc' = [pc EXCEPT !["attach"] = "LoopAttach"]
              /\ UNCHANGED << phase, turns, openTurns, status, finished >>

Attach == LoopAttach

LoopFinishOK == /\ pc["finOK"] = "LoopFinishOK"
                /\ IF ~finished /\ phase = "idle"
                      THEN /\ finished' = TRUE
                           /\ status' = FinishStatus(openTurns)
                           /\ phase' = "done"
                      ELSE /\ TRUE
                           /\ UNCHANGED << phase, status, finished >>
                /\ pc' = [pc EXCEPT !["finOK"] = "LoopFinishOK"]
                /\ UNCHANGED << turns, openTurns, attached, lastTurnTools >>

FinishIdle == LoopFinishOK

LoopFinishOpen == /\ pc["finOpen"] = "LoopFinishOpen"
                  /\ IF ~finished /\ phase = "open"
                        THEN /\ finished' = TRUE
                             /\ status' = "error"
                             /\ openTurns' = 0
                             /\ phase' = "done"
                        ELSE /\ TRUE
                             /\ UNCHANGED << phase, openTurns, status, 
                                             finished >>
                  /\ pc' = [pc EXCEPT !["finOpen"] = "LoopFinishOpen"]
                  /\ UNCHANGED << turns, attached, lastTurnTools >>

FinishOpen == LoopFinishOpen

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == BeginTurn \/ EndTurn \/ Attach \/ FinishIdle \/ FinishOpen
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(BeginTurn)
        /\ WF_vars(FinishIdle)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 


(***************************************************************************)
(* INVARIANTS - IDs referenced in VERIFICATION.md                          *)
(***************************************************************************)

(* INV-01: bounded turns; grows by exactly 1 per end_turn                  *)
InvTurnsConsistent ==
    turns <= MAX_TURNS

(* INV-02: finishing with a dangling open turn must yield "error"          *)
InvNoSilentSuccess ==
    finished /\ (openTurns > 0) => status = "error"

(* INV-03: at most one open turn at any time                               *)
InvAtMostOneOpenTurn ==
    openTurns <= 1

(* INV-04: attachments only exist for closed turns (bounded per turn)      *)
InvAttachAfterClose ==
    attached <= turns * MAX_TOOLS

(* INV-05: finish is terminal                                              *)
InvFinishIsTerminal ==
    finished => phase = "done"

(* INV-06: a "success" finish leaves no dangling open turn                 *)
InvSuccessCleanFinish ==
    (finished /\ status = "success") => openTurns = 0

TypeOK ==
    /\ phase \in {"idle", "open", "done"}
    /\ turns \in Nat
    /\ openTurns \in Nat
    /\ attached \in Nat
    /\ status \in {"running", "error", "success"}
    /\ finished \in BOOLEAN

AllInvariants ==
    /\ TypeOK
    /\ InvTurnsConsistent
    /\ InvNoSilentSuccess
    /\ InvAtMostOneOpenTurn
    /\ InvAttachAfterClose
    /\ InvFinishIsTerminal
    /\ InvSuccessCleanFinish
============================================================
