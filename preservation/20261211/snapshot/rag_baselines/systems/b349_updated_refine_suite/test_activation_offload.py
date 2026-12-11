import unittest
import torch
from systems.b349_updated_refine_suite.activation_offload import ActivationOffload

class OffloadTests(unittest.TestCase):
 def test_hook_preserves_values_and_gradients(self):
  torch.manual_seed(349)
  m=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.SiLU(),torch.nn.Linear(16,3)).double()
  x=torch.randn(5,8,dtype=torch.float64);target=torch.randn(5,3,dtype=torch.float64)
  out=m(x);((out-target)**2).mean().backward();expected=out.detach().clone();gradients=[p.grad.clone() for p in m.parameters()]
  m.zero_grad(set_to_none=True)
  policy=ActivationOffload(m.parameters(),minimum_elements=1)
  with policy.context():
   out=m(x);((out-target)**2).mean().backward()
  self.assertTrue(torch.equal(out,expected))
  for p,g in zip(m.parameters(),gradients):self.assertTrue(torch.equal(p.grad,g))
 def test_parameter_views_are_identified_by_storage(self):
  p=torch.nn.Parameter(torch.randn(3,4));policy=ActivationOffload([p],minimum_elements=1);v=p.T
  self.assertIn((v.device.type,v.device.index,v.untyped_storage().data_ptr()),policy.parameters)

if __name__=='__main__':unittest.main()
