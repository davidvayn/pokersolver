//! Session-local traversal storage, reused across siblings and updates. This is
//! not a value cache: each entry is overwritten before it can be read again.
use super::tree::Node;
use crate::rules::Phase;

pub(super) struct Frame {
    pub own: Vec<f64>,
    pub other: Vec<f64>,
    pub children: Vec<f64>,
    pub masses: Vec<f64>,
}
pub(super) struct EvalFrame {
    pub other: Vec<f64>,
    pub child: Vec<f64>,
    pub response: Vec<f64>,
    pub masses: Vec<f64>,
}
pub(super) fn evaluation(training: &[Frame]) -> Vec<EvalFrame> {
    training
        .iter()
        .map(|frame| EvalFrame {
            other: vec![0.0; frame.other.len()],
            child: vec![0.0; frame.own.len()],
            response: vec![0.0; frame.own.len()],
            masses: vec![0.0; frame.masses.len()],
        })
        .collect()
}

pub(super) fn frames(nodes: &[Node], rows: usize) -> Vec<Frame> {
    fn visit(nodes: &[Node], id: usize, depth: usize, widths: &mut Vec<usize>) {
        if widths.len() <= depth {
            widths.push(1);
        }
        if nodes[id].state.phase == Phase::Decision {
            widths[depth] = widths[depth].max(nodes[id].children.len());
        }
        for &child in &nodes[id].children {
            visit(nodes, child, depth + 1, widths);
        }
    }
    let mut widths = Vec::new();
    visit(nodes, 0, 0, &mut widths);
    widths
        .into_iter()
        .map(|width| Frame {
            own: vec![0.0; rows],
            other: vec![0.0; rows],
            children: vec![0.0; rows * width],
            masses: vec![0.0; rows],
        })
        .collect()
}
