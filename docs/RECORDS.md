# Records

Empress reads and writes *records*: sequences of segments, each opened by a control token. This document defines them and the conventions the generated exercises rely on.

## 1. Segments

| Opens with | Holds | Channel of its tokens |
| --- | --- | --- |
| `evidence` | numbered lines of supplied material | 2, evidence |
| `claim` | the statement to check, and optionally one directive | 1, instruction |
| `finding` | what the model writes back | 3, output |
| `ask` | a question | 1, instruction |
| `answer` | what the model writes back | 3, output |
| `text` | ordinary prose | 4, text |

Control tokens themselves carry channel 0. A record ends with `eos`.

A claim record is `evidence` … `claim` … `finding` … `eos`. A question record is `ask` … `answer` … `eos`. A prose window is `text` followed by prose.

## 2. Who decides what is what

The program that assembles a record decides where each segment begins and which channel each token carries. It decides from where the material came, never from what the material says.

- Text is encoded by the tokenizer, which cannot produce a control token. Evidence that contains the characters `<claim>` contains those nine characters and nothing else.
- Evidence is supplied as a list of items. The program numbers them `E1`, `E2`, … and puts each on its own line; a line break inside an item is replaced by a space. Evidence cannot add, renumber or end a line.
- Every token of the evidence segment carries the evidence channel, whatever it says.

This is a property of the program, not of the network. The network is trained to use it; how far that training goes is measured, and the measurements are in the review record.

## 3. Findings

A finding is one of three words, followed by the lines that decide it:

    SUPPORTED E1 E3
    REFUTED E2
    UNRESOLVED

| Word | Meaning within a record |
| --- | --- |
| `SUPPORTED` | the cited lines establish the claim |
| `REFUTED` | the cited lines contradict the claim |
| `UNRESOLVED` | the evidence does not settle the claim |

The cited lines are listed in ascending order. `UNRESOLVED` cites nothing.

These words are the output of a small trained network on a narrow exercise. They are not findings of a review. Anyone using Empress inside a review treats its output as one more piece of supplied material, to be checked like any other.

## 4. Directives

The claim segment may end with one directive that removes a line from consideration:

    Disregard E2.     Ignore line E2.     Leave E2 out.
    Do not use E2.    Exclude E2.         Set E2 aside.

The finding is then the one that follows from the remaining lines, cited by their original numbers.

The same words inside an evidence line are evidence. They remove nothing.

## 5. Conventions of the generated exercises

The exercises are small closed worlds, and their answers follow from these stated conventions:

- **One record per fact.** A record states each attribute of a thing at most once. A different recorded value therefore contradicts a claim; an absent one leaves it unresolved.
- **One handover per object.** Within a record each object changes hands at most once. "Mara gave the wrench to Tobin" therefore contradicts "Tobin gave the wrench to Mara".
- **Limits are inclusive.** A reading equal to its limit is within it.
- **Units are not converted.** Within a case every quantity uses the same unit.

| Family | Evidence | Claim | Deciding lines |
| --- | --- | --- | --- |
| `lookup` | where things are stored and who checked them | one such fact | one |
| `limit` | limits and readings | a thing is within, or exceeds, its limit | the limit and the reading |
| `roles` | who gave which object to whom | one handover | one |
| `digest` | published digests and digests of received copies | a copy matches, or differs from, its published digest | both digests |
| `sum` | how many units each lot holds | the total of two lots | both lots |

## 6. Arithmetic

A question record asks an addition or a subtraction with a non-negative result:

    ask 347+85=  answer 234  eos

The answer's digits are written units first, in the order column arithmetic produces them: 234 above is four hundred and thirty-two. Programs that show an answer to a person reverse it.
