package minitorch;

import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

/** What the strict products and einsum refuse, as PyTorch does. */
class ProductTest {
    @Test
    void whatPyTorchRefusesIsRefused() {
        Tensor table = Torch.zeros(2, 3);
        Tensor vector = Torch.zeros(3);
        assertThrows(IllegalArgumentException.class, () -> vector.mm(table));
        assertThrows(IllegalArgumentException.class, () -> table.mm(vector));
        assertThrows(IllegalArgumentException.class, () -> table.bmm(table));
        assertThrows(IllegalArgumentException.class, () -> Torch.zeros(1, 2, 3).bmm(table));
        assertThrows(IllegalArgumentException.class, () -> Torch.zeros(2, 2, 3).bmm(Torch.zeros(3, 3, 2)));
        assertThrows(IllegalArgumentException.class, () -> vector.mv(vector));
        assertThrows(IllegalArgumentException.class, () -> table.mv(table));
        assertThrows(IllegalArgumentException.class, () -> vector.dot(Torch.zeros(2)));
        assertThrows(IllegalArgumentException.class, () -> table.dot(vector));
        assertThrows(IllegalArgumentException.class, () -> vector.dot(table));
        assertThrows(IllegalArgumentException.class, () -> table.outer(vector));
        assertThrows(IllegalArgumentException.class, () -> vector.outer(table));
        assertThrows(IllegalArgumentException.class, vector::trace);
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("ij,jk->ik", table));
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("ijk->i", table));
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("i1->i", table));
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("ij->iz", table));
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("ij->ii", table));
        assertThrows(IllegalArgumentException.class, () -> Torch.einsum("ij,ij->i", table, Torch.zeros(3, 3)));
    }
}
